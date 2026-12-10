// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native tokenizer library shared by the ONNX Runtime and Torch adapters.
#[cfg(feature = "standalone")]
use std::{ffi::CString, panic::catch_unwind, ptr, sync::OnceLock};

#[cfg(feature = "standalone")]
use ort::{operator::OperatorDomain, AsPointer};
#[cfg(feature = "standalone")]
use ort_sys::{OrtApiBase, OrtErrorCode, OrtSessionOptions, OrtStatus};

// ORT sessions borrow the operator domain. Keep one domain alive for the plugin's
// lifetime, rather than leaking a domain per session. usize stores its address
// without claiming that arbitrary ORT pointer operations are thread-safe.
#[cfg(feature = "standalone")]
static DOMAIN: OnceLock<Result<usize, String>> = OnceLock::new();
#[cfg(feature = "standalone")]
static API_ADDRESS: OnceLock<usize> = OnceLock::new();

#[cfg(feature = "standalone")]
#[no_mangle]
/// Register LEAPP text operators with an ONNX Runtime host.
///
/// # Safety
/// Both pointers must be valid, non-null objects supplied by ONNX Runtime.
/// The host API library must remain loaded while the plugin or its sessions
/// can call that API, including during process shutdown.
pub unsafe extern "system" fn RegisterCustomOps(
    options: *mut OrtSessionOptions,
    base: *const OrtApiBase,
) -> *mut OrtStatus {
    let api = ((*base).GetApi)(23);
    if api.is_null() {
        let old = ((*base).GetApi)(17);
        return ((*old).CreateStatus)(
            OrtErrorCode::ORT_FAIL,
            c"LEAPP text operators require ONNX Runtime 1.23 or newer".as_ptr(),
        )
        .0;
    }
    let result = catch_unwind(|| -> Result<*mut OrtStatus, String> {
        let address = *API_ADDRESS.get_or_init(|| {
            ort::set_api(ptr::read(api));
            api as usize
        });
        if address != api as usize {
            return Err("LEAPP text plugin cannot share two ONNX Runtime API instances".into());
        }
        let domain = DOMAIN.get_or_init(|| {
            OperatorDomain::new("com.leapp.text")
                .and_then(|domain| domain.add(engine::HfTokenizerUtf8))
                .map(|domain| Box::into_raw(Box::new(domain)) as usize)
                .map_err(|error| error.to_string())
        });
        let address = domain.as_ref().map_err(Clone::clone)?;
        let domain = &*(*address as *const OperatorDomain);
        Ok(((*api).AddCustomOpDomain)(options, domain.ptr().cast_mut()).0)
    });
    match result {
        Ok(Ok(status)) => status,
        failure => {
            let message = match failure {
                Ok(Err(message)) => message,
                _ => "Panic while registering LEAPP text operators".into(),
            };
            let message = CString::new(message.replace('\0', " ")).unwrap();
            ((*api).CreateStatus)(OrtErrorCode::ORT_FAIL, message.as_ptr()).0
        }
    }
}

/// Shared tokenizer engine and ONNX kernel.
pub(crate) mod engine {
    use ort::{
        operator::{
            BoxedKernel, ComputeContext, KernelContext, Operator, OperatorInput, OperatorOutput,
        },
        value::TensorElementType,
        Error, Result,
    };
    use std::{
        collections::HashMap,
        panic::{catch_unwind, AssertUnwindSafe},
        sync::{Arc, Mutex, OnceLock},
    };
    use tokenizers::{Encoding, Tokenizer};

    // ORT calls kernels through non-unwinding C callbacks, where a panic would abort.
    fn guarded<T>(function: impl FnOnce() -> Result<T>) -> Result<T> {
        catch_unwind(AssertUnwindSafe(function))
            .unwrap_or_else(|_| Err(Error::new("panic in native tokenizer")))
    }

    pub(super) fn tokenizer(json: &[u8]) -> std::result::Result<Arc<Tokenizer>, String> {
        static CACHE: OnceLock<Mutex<HashMap<Vec<u8>, Arc<Tokenizer>>>> = OnceLock::new();
        let cache = CACHE.get_or_init(Mutex::default);
        if let Some(item) = cache.lock().map_err(|e| e.to_string())?.get(json) {
            return Ok(Arc::clone(item));
        }
        let parsed = Arc::new(Tokenizer::from_bytes(json).map_err(|e| e.to_string())?);
        let mut cache = cache.lock().map_err(|e| e.to_string())?;
        if cache.len() >= 32 {
            cache.clear();
        }
        Ok(Arc::clone(cache.entry(json.to_vec()).or_insert(parsed)))
    }

    pub(super) fn field(encoded: &[Encoding], index: usize) -> impl Iterator<Item = i64> + '_ {
        encoded
            .iter()
            .flat_map(move |row| match index {
                0 => row.get_ids(),
                1 => row.get_attention_mask(),
                _ => row.get_type_ids(),
            })
            .copied()
            .map(i64::from)
    }

    pub fn encode(
        tokenizer: &Tokenizer,
        bytes: &[u8],
        lengths: &[i64],
        capacity: usize,
        special: bool,
    ) -> std::result::Result<Vec<Encoding>, String> {
        if lengths.is_empty()
            || capacity == 0
            || bytes.len()
                != lengths
                    .len()
                    .checked_mul(capacity)
                    .ok_or("text size overflow")?
        {
            return Err("expected uint8[batch, capacity] and int64[batch], with nonempty batch and positive capacity".into());
        }
        let texts = lengths
            .iter()
            .enumerate()
            .map(|(row, &length)| {
                let length = usize::try_from(length).map_err(|_| "negative UTF-8 length")?;
                if length > capacity {
                    return Err("UTF-8 length exceeds capacity".into());
                }
                std::str::from_utf8(&bytes[row * capacity..row * capacity + length])
                    .map_err(|e| e.to_string())
            })
            .collect::<std::result::Result<Vec<_>, String>>()?;
        // Batches hold one string. Parallel encoding would start rayon's global
        // pool, one thread per CPU, in each statically linked copy.
        tokenizers::utils::parallelism::set_parallelism(false);
        let encoded = tokenizer
            .encode_batch(texts, special)
            .map_err(|e| e.to_string())?;
        let width = encoded[0].len();
        if encoded.iter().any(|item| item.len() != width) {
            return Err("tokenizer configuration must enable batch padding".into());
        }
        Ok(encoded)
    }

    pub struct HfTokenizerUtf8;
    impl Operator for HfTokenizerUtf8 {
        type Kernel<'attr> = BoxedKernel<'attr>;
        fn name(&self) -> &str {
            "HfTokenizerUtf8"
        }
        fn versions(&self) -> std::ops::RangeInclusive<u32> {
            1..=1
        }
        fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
            [
                OperatorInput::required(TensorElementType::Uint8),
                OperatorInput::required(TensorElementType::Int64),
            ]
        }
        fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
            std::iter::repeat_with(|| OperatorOutput::required(TensorElementType::Int64)).take(3)
        }
        fn create_kernel<'attr>(
            &self,
            context: &KernelContext<'attr>,
        ) -> Result<Self::Kernel<'attr>> {
            let json: String = context
                .get("tokenizer_json")
                .ok_or_else(|| Error::new("missing tokenizer_json"))?;
            let tokenizer = tokenizer(json.as_bytes()).map_err(Error::new)?;
            let special = context.get::<i64>("add_special_tokens").unwrap_or(1) != 0;
            let kernel = move |context: &ComputeContext| {
                let input = context
                    .input(0)?
                    .ok_or_else(|| Error::new("missing UTF-8 bytes"))?;
                let lengths = context
                    .input(1)?
                    .ok_or_else(|| Error::new("missing UTF-8 lengths"))?;
                let (shape, bytes) = input.try_extract_tensor::<u8>()?;
                let (length_shape, lengths) = lengths.try_extract_tensor::<i64>()?;
                if shape.len() != 2 || length_shape.as_ref() != [shape[0]] {
                    return Err(Error::new("UTF-8 tensor shape mismatch"));
                }
                let encoded = encode(&tokenizer, bytes, lengths, shape[1] as usize, special)
                    .map_err(Error::new)?;
                for index in 0..3 {
                    let mut output = context
                        .output(index, [encoded.len() as i64, encoded[0].len() as i64])?
                        .ok_or_else(|| Error::new("missing token output"))?;
                    let (_, data) = output.try_extract_tensor_mut::<i64>()?;
                    for (target, value) in data.iter_mut().zip(field(&encoded, index)) {
                        *target = value;
                    }
                }
                Ok(())
            };
            Ok(Box::new(move |context: &ComputeContext| {
                guarded(|| kernel(context))
            }))
        }
    }
}
#[cfg(feature = "standalone")]
mod ffi {
    use super::engine::{encode, field, tokenizer};
    use std::{
        cell::RefCell,
        ffi::{c_char, CString},
        panic::{catch_unwind, AssertUnwindSafe},
        ptr,
    };

    thread_local! { static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default()); }
    fn ffi<T>(function: impl FnOnce() -> std::result::Result<T, String>) -> Option<T> {
        match catch_unwind(AssertUnwindSafe(function)) {
            Ok(Ok(value)) => Some(value),
            failure => {
                let error = match failure {
                    Ok(Err(error)) => error,
                    _ => "panic in native tokenizer".into(),
                };
                LAST_ERROR.with(|slot| {
                    *slot.borrow_mut() = CString::new(error.replace('\0', " ")).unwrap()
                });
                None
            }
        }
    }

    #[repr(C)]
    pub struct TokenBatch {
        pub rows: i64,
        pub width: i64,
        pub data: *const i64,
        owned: Vec<i64>,
    }

    #[no_mangle]
    pub extern "C" fn leapp_text_error() -> *const c_char {
        LAST_ERROR.with(|slot| slot.borrow().as_ptr())
    }

    /// # Safety
    /// `batch` must be null or an unreleased result from `leapp_tokenize_config`.
    #[no_mangle]
    pub unsafe extern "C" fn leapp_token_batch_destroy(batch: *mut TokenBatch) {
        if !batch.is_null() {
            drop(Box::from_raw(batch));
        }
    }
    /// # Safety
    /// JSON, bytes, and lengths must reference `json_len` bytes, `rows * capacity`
    /// bytes, and `rows` aligned int64 values throughout this call.
    /// Release a nonnull result with `leapp_token_batch_destroy`.
    #[no_mangle]
    pub unsafe extern "C" fn leapp_tokenize_config(
        json: *const u8,
        json_len: usize,
        bytes: *const u8,
        lengths: *const i64,
        rows: usize,
        capacity: usize,
        special: bool,
    ) -> *mut TokenBatch {
        ffi(|| {
            let size = rows.checked_mul(capacity).ok_or("UTF-8 size overflow")?;
            let tokenizer = tokenizer(std::slice::from_raw_parts(json, json_len))?;
            let encoded = encode(
                &tokenizer,
                std::slice::from_raw_parts(bytes, size),
                std::slice::from_raw_parts(lengths, rows),
                capacity,
                special,
            )?;
            let owned: Vec<_> = (0..3).flat_map(|index| field(&encoded, index)).collect();
            Ok(Box::into_raw(Box::new(TokenBatch {
                rows: rows as i64,
                width: encoded[0].len() as i64,
                data: owned.as_ptr(),
                owned,
            })))
        })
        .unwrap_or(ptr::null_mut())
    }
}
