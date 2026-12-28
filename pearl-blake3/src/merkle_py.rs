//! Python bindings for [`MerkleTree`] and [`MerkleProof`], and the tree's
//! keyed chunk and parent compressions.
//!
//! Provides the Python `MerkleTree` class and `#[pymethods]` for [`MerkleProof`],
//! and [`chunk_cvs`], [`parent_cvs`] and [`root_cv`]: a caller that holds only part of a
//! tree's leaves (an expert-parallel miner's slice of B) rebuilds and opens its nodes with
//! them, exactly as [`MerkleTree`] hashes them.

use blake3::{CHUNK_LEN, OUT_LEN};
use pyo3::{
    buffer::PyBuffer,
    exceptions::{PyMemoryError, PyRuntimeError, PyValueError},
    pyfunction, pymethods,
    types::PyBytes,
    Bound, PyResult, Python,
};
use rayon::{prelude::*, ThreadPool, ThreadPoolBuilder};
use std::sync::OnceLock;

use crate::hasher::{Blake3Hasher, Digest};
use crate::merkle::{subtree_cvs, MerkleProof, MerkleTree};

fn parse_key(key: &[u8]) -> PyResult<Digest> {
    key.try_into().map_err(|_| {
        PyValueError::new_err(format!(
            "key must be exactly {} bytes, got {}",
            OUT_LEN,
            key.len()
        ))
    })
}

fn parse_digests(bytes: &[u8], name: &str) -> PyResult<Vec<Digest>> {
    if !bytes.len().is_multiple_of(OUT_LEN) {
        return Err(PyValueError::new_err(format!(
            "{name} ({} bytes) must be whole {OUT_LEN}-byte digests",
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(OUT_LEN)
        .map(|digest| digest.try_into().expect("chunks_exact yields digests"))
        .collect())
}

/// The keyed chaining values of the consecutive `chunk_len`-byte leaves `data`,
/// the first being leaf `first_leaf` of its tree (leaf `i` hashes at chunk
/// counter `i`), concatenated: the tree's leaf nodes, as [`MerkleTree`] hashes them.
#[pyfunction]
#[cfg_attr(not(feature = "extension-module"), allow(dead_code))]
#[pyo3(signature = (data, key, first_leaf, chunk_len = CHUNK_LEN))]
pub(crate) fn chunk_cvs<'py>(
    py: Python<'py>,
    data: &[u8],
    key: &[u8],
    first_leaf: u64,
    chunk_len: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let key = parse_key(key)?;
    let cvs = py
        .allow_threads(|| subtree_cvs(data, key, first_leaf, chunk_len, 1))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, cvs.as_flattened()))
}

/// The keyed non-root parents of the concatenated child chaining values
/// `left[i]` and `right[i]`, concatenated: one tree layer up.
#[pyfunction]
#[cfg_attr(not(feature = "extension-module"), allow(dead_code))]
pub(crate) fn parent_cvs<'py>(
    py: Python<'py>,
    left: &[u8],
    right: &[u8],
    key: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let hasher = Blake3Hasher::with_key(parse_key(key)?);
    let (left, right) = (parse_digests(left, "left")?, parse_digests(right, "right")?);
    if left.len() != right.len() {
        return Err(PyValueError::new_err(format!(
            "left holds {} digests, right {}",
            left.len(),
            right.len()
        )));
    }
    let parents: Vec<Digest> = left
        .iter()
        .zip(&right)
        .map(|(l, r)| hasher.parent_cv(l, r))
        .collect();
    Ok(PyBytes::new(py, parents.as_flattened()))
}

/// The keyed root of the tree whose top two nodes are `left` and `right`
/// (each one 32-byte chaining value): [`MerkleTree`]'s ROOT-flagged root.
#[pyfunction]
#[cfg_attr(not(feature = "extension-module"), allow(dead_code))]
pub(crate) fn root_cv<'py>(
    py: Python<'py>,
    left: &[u8],
    right: &[u8],
    key: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let hasher = Blake3Hasher::with_key(parse_key(key)?);
    let one = |bytes: &[u8], name: &str| -> PyResult<Digest> {
        bytes.try_into().map_err(|_| {
            PyValueError::new_err(format!(
                "{name} must be exactly {OUT_LEN} bytes, got {}",
                bytes.len()
            ))
        })
    };
    Ok(PyBytes::new(
        py,
        &hasher.root_cv(&one(left, "left")?, &one(right, "right")?),
    ))
}

/// Environment variable that sets the thread count of the Python build pool.
const BUILD_THREADS_ENV: &str = "PEARL_MERKLE_BUILD_THREADS";

/// Default threads in the pool that builds Python's multi-leaf trees. A miner builds them inside a
/// serving process, so they must not take every core; more than eight cost more CPU for little time.
const DEFAULT_BUILD_THREADS: usize = 8;

/// Each task of a large build copies this much.
const COPY_BYTES: usize = 1 << 20;

fn build_threads() -> PyResult<usize> {
    let raw = match std::env::var(BUILD_THREADS_ENV) {
        Ok(raw) => raw,
        Err(std::env::VarError::NotPresent) => return Ok(DEFAULT_BUILD_THREADS),
        Err(std::env::VarError::NotUnicode(raw)) => {
            return Err(PyValueError::new_err(format!(
                "{BUILD_THREADS_ENV} must be a positive integer, got {raw:?}"
            )));
        }
    };
    match raw.parse::<usize>() {
        Ok(n) if n > 0 => Ok(n),
        _ => Err(PyValueError::new_err(format!(
            "{BUILD_THREADS_ENV} must be a positive integer, got {raw:?}"
        ))),
    }
}

/// The pool, started on first use. Reads [`BUILD_THREADS_ENV`] once when starting; a failed start
/// is not cached, so the next build retries.
fn build_pool() -> PyResult<&'static ThreadPool> {
    static POOL: OnceLock<ThreadPool> = OnceLock::new();
    if let Some(pool) = POOL.get() {
        return Ok(pool);
    }
    let threads = build_threads()?;
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("merkle-{i}"))
        .build()
        .map_err(|e| PyRuntimeError::new_err(format!("cannot start the tree build pool: {e}")))?;
    Ok(POOL.get_or_init(|| pool))
}

/// A tree over its own copy of `data`, copied and hashed on the current rayon pool. Only for
/// `py_new`, whose caller keeps `data`'s memory as that contract requires.
fn copy_and_build(data: &PyBuffer<u8>, key: Digest, chunk_len: usize) -> PyResult<MerkleTree> {
    let len = data.len_bytes();
    let mut owned = Vec::<u8>::new();
    owned
        .try_reserve_exact(len)
        .map_err(|_| PyMemoryError::new_err(format!("cannot allocate {len} bytes for the tree")))?;
    owned.spare_capacity_mut()[..len]
        .par_chunks_mut(COPY_BYTES)
        .enumerate()
        .for_each(|(i, piece)| {
            // SAFETY: `data` has `len` contiguous bytes, which the caller of `py_new` keeps in
            // place and unwritten until it returns (the export alone does not), and `piece` is
            // as long as the part of them it starts at. No reference to the shared bytes is made.
            unsafe {
                let source = data.buf_ptr().cast::<u8>().add(i * COPY_BYTES);
                std::ptr::copy_nonoverlapping(source, piece.as_mut_ptr().cast(), piece.len());
            }
        });
    // SAFETY: the pieces cover the first `len` bytes, and every one has been written.
    unsafe { owned.set_len(len) };
    MerkleTree::from_vec(owned, key, chunk_len).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Trees of at least this many bytes are freed without the GIL. A smaller one is freed in well
/// under a millisecond, too little to be worth handing the GIL to another thread.
const RELEASE_GIL_BYTES: usize = 4 << 20;

/// Python's `MerkleTree`. It is a class of its own because dropping a large one takes the GIL,
/// which a [`MerkleTree`] dropped by Rust code, perhaps on a worker thread, must never wait for.
#[pyo3::pyclass(name = "MerkleTree")]
pub struct PyMerkleTree(Option<MerkleTree>);

impl PyMerkleTree {
    fn tree(&self) -> &MerkleTree {
        self.0.as_ref().expect("only drop takes the tree")
    }
}

impl Drop for PyMerkleTree {
    /// Frees a large tree without the GIL: unmapping hundreds of MiB takes milliseconds.
    fn drop(&mut self) {
        if self.tree().data_len() >= RELEASE_GIL_BYTES {
            let tree = self.0.take();
            Python::with_gil(|py| py.allow_threads(|| drop(tree)));
        }
    }
}

#[pymethods]
impl PyMerkleTree {
    /// Copies and hashes `data`, any C-contiguous byte buffer, without the GIL. Trees with at most
    /// one leaf (`len(data) <= chunk_len`) build on the calling thread; every other tree builds on
    /// a shared Rayon pool whose size is set once on first use by `PEARL_MERKLE_BUILD_THREADS`
    /// (positive integer, default 8; `RAYON_NUM_THREADS` has no effect).
    ///
    /// Until the call returns, nothing may write to, resize, move or free `data`'s memory: no
    /// other thread, no other process that shares it, and no unfinished GPU copy into it. In
    /// practice a write leaves a mix of old and new bytes in the copy (the tree hashes and opens
    /// only that copy, so its proofs still match its root); the rest can make the copy read freed
    /// memory. The buffer export prevents that for `bytes` and `bytearray`, but not for a view of
    /// a torch tensor: `share_memory_()` still moves its storage.
    #[new]
    #[pyo3(signature = (data, key, chunk_len = CHUNK_LEN))]
    fn py_new(py: Python<'_>, data: PyBuffer<u8>, key: &[u8], chunk_len: usize) -> PyResult<Self> {
        let key = parse_key(key)?;
        if !data.is_c_contiguous() {
            return Err(PyValueError::new_err("data must be C-contiguous"));
        }
        if data.len_bytes() <= chunk_len {
            let owned = data.to_vec(py)?;
            let tree = py
                .allow_threads(|| MerkleTree::from_vec(owned, key, chunk_len))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            return Ok(Self(Some(tree)));
        }
        py.allow_threads(|| build_pool()?.install(|| copy_and_build(&data, key, chunk_len)))
            .map(|tree| Self(Some(tree)))
    }

    #[getter(root)]
    fn py_root<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.tree().root())
    }

    #[getter(leaf_hashes)]
    fn py_leaf_hashes<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyBytes>> {
        self.tree()
            .leaf_hashes()
            .iter()
            .map(|h| PyBytes::new(py, h))
            .collect()
    }

    #[pyo3(name = "get_multileaf_proof")]
    fn py_get_multileaf_proof(&self, leaf_indices: Vec<usize>) -> MerkleProof {
        self.tree().get_multileaf_proof(&leaf_indices)
    }

    #[staticmethod]
    #[pyo3(name = "compute_leaf_indices_from_rows")]
    #[pyo3(signature = (row_indices, shape, chunk_len = CHUNK_LEN))]
    fn py_compute_leaf_indices_from_rows(
        row_indices: Vec<usize>,
        shape: (usize, usize),
        chunk_len: usize,
    ) -> PyResult<Vec<usize>> {
        MerkleTree::compute_leaf_indices_from_rows(&row_indices, shape, chunk_len)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

#[pymethods]
impl MerkleProof {
    #[new]
    fn py_new(
        leaf_data: Vec<Vec<u8>>,
        leaf_indices: Vec<usize>,
        root: &[u8],
        siblings: Vec<Vec<u8>>,
        total_leaves: usize,
    ) -> PyResult<Self> {
        Self::check_equal_allowed_leaves(&leaf_data).map_err(PyValueError::new_err)?;
        let root: Digest = root.try_into().map_err(|_| {
            PyValueError::new_err(format!("root must be exactly {} bytes", OUT_LEN))
        })?;
        let siblings: Vec<Digest> = siblings
            .into_iter()
            .map(|v| {
                v.try_into().map_err(|_| {
                    PyValueError::new_err(format!(
                        "siblings entries must be exactly {} bytes",
                        OUT_LEN
                    ))
                })
            })
            .collect::<PyResult<_>>()?;
        Ok(Self {
            leaf_data,
            leaf_indices,
            total_leaves,
            root,
            siblings,
        })
    }

    #[getter(leaf_data)]
    fn py_leaf_data(&self) -> Vec<Vec<u8>> {
        self.leaf_data.clone()
    }

    #[getter(leaf_indices)]
    fn py_leaf_indices(&self) -> Vec<usize> {
        self.leaf_indices.clone()
    }

    #[getter(total_leaves)]
    fn py_total_leaves(&self) -> usize {
        self.total_leaves
    }

    #[getter(root)]
    fn py_root<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.root)
    }

    #[getter(siblings)]
    fn py_siblings<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyBytes>> {
        self.siblings
            .iter()
            .map(|sibling| PyBytes::new(py, sibling))
            .collect()
    }

    #[getter(chunk_len)]
    fn py_chunk_len(&self) -> usize {
        self.chunk_len()
    }

    #[pyo3(name = "verify")]
    fn py_verify(&self, key: &[u8]) -> PyResult<bool> {
        let key: Digest = key
            .try_into()
            .map_err(|_| PyValueError::new_err(format!("key must be exactly {} bytes", OUT_LEN)))?;
        Ok(self.verify(key))
    }

    #[pyo3(name = "extract_bytes")]
    fn py_extract_bytes(&self, global_start: usize, length: usize) -> PyResult<Vec<u8>> {
        self.extract_bytes(global_start, length)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}
