mod traits;
pub(crate) use traits::*;
pub use traits::{
    blocked_householder_qr, blocked_householder_qr_threaded, blocked_householder_qr_wire_threaded,
    XgemmScalar, XgesvdScalar, XpotrfScalar, XsyevrScalar, XsymvScalar, Xsyr2kScalar, XsyrkScalar,
};
mod cholesky;
pub(crate) use cholesky::*;
mod syevr;
pub(crate) use syevr::*;
mod svd;
pub(crate) use svd::*;

mod gemm;
mod gram;
pub(crate) use gram::{exact_gram_upper, GramLayout};
mod symv;
mod syr2k;
mod syrk;
pub(crate) use syrk::syrk_upper_dispatch;
