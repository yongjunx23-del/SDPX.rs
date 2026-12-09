mod traits;
pub(crate) use traits::*;
pub use traits::{
    XgemmScalar, XgesvdScalar, XpotrfScalar, XsyevrScalar, XsymvScalar, Xsyr2kScalar, XsyrkScalar,
};
mod cholesky;
pub(crate) use cholesky::*;
mod syevr;
pub(crate) use syevr::*;
mod svd;
pub(crate) use svd::*;

mod gemm;
mod symv;
mod syr2k;
mod syrk;
