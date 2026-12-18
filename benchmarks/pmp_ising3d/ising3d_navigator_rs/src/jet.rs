//! Forward derivatives with respect to the two external dimensions.
//! All arithmetic (including the derivatives) uses the selected MPFR width.
use num_traits::{One, Zero};
use sdpx_arithmetic::Scalar;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

pub trait Field:
    Copy
    + Send
    + Sync
    + PartialEq
    + One
    + Zero
    + AddAssign
    + Sub<Output = Self>
    + SubAssign
    + MulAssign
    + Div<Output = Self>
    + DivAssign
    + Neg<Output = Self>
{
    fn f(x: f64) -> Self;
    fn i(x: i64) -> Self {
        Self::f(x as f64)
    }
    fn u(x: usize) -> Self {
        Self::f(x as f64)
    }
    fn power(self, n: Self) -> Self;
    fn root(self) -> Self;
}
impl<S: Scalar> Field for S {
    fn f(x: f64) -> Self {
        Self::from_f64(x).unwrap()
    }
    fn power(self, n: Self) -> Self {
        self.powf(n)
    }
    fn root(self) -> Self {
        self.sqrt()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jet<S> {
    pub v: S,
    pub d: [S; 2],
}
impl<S: Scalar> Jet<S> {
    pub fn constant(v: S) -> Self {
        Self {
            v,
            d: [S::zero(); 2],
        }
    }
    pub fn variable(v: S, axis: usize) -> Self {
        let mut x = Self::constant(v);
        x.d[axis] = S::one();
        x
    }
}
impl<S: Scalar> Field for Jet<S> {
    fn f(x: f64) -> Self {
        Self::constant(S::f(x))
    }
    fn power(self, n: Self) -> Self {
        let v = self.v.powf(n.v);
        // All powers in the crossing recursion have constant bases. In
        // particular (-4)^k has no derivative and cannot use log(-4).
        debug_assert!(self.d == [S::zero(); 2]);
        if n.d == [S::zero(); 2] {
            return Self::constant(v);
        }
        let slope = v * self.v.ln();
        Self {
            v,
            d: n.d.map(|x| slope * x),
        }
    }
    fn root(self) -> Self {
        debug_assert!(self.d == [S::zero(); 2]);
        Self::constant(self.v.sqrt())
    }
}
impl<S: Scalar> One for Jet<S> {
    fn one() -> Self {
        Self::constant(S::one())
    }
}
impl<S: Scalar> Zero for Jet<S> {
    fn zero() -> Self {
        Self::constant(S::zero())
    }
    fn is_zero(&self) -> bool {
        *self == Self::zero()
    }
}
impl<S: Scalar> Neg for Jet<S> {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            d: self.d.map(|x| -x),
        }
    }
}
macro_rules! linear {
    ($tr:ident, $fn:ident, $op:tt) => {
        impl<S:Scalar> $tr for Jet<S> {
            type Output=Self;
            #[inline] fn $fn(self,r:Self)->Self {
                Self{v:self.v $op r.v, d:[self.d[0] $op r.d[0],self.d[1] $op r.d[1]]}
            }
        }
    }
}
linear!(Add,add,+);
linear!(Sub,sub,-);
impl<S: Scalar> Mul for Jet<S> {
    type Output = Self;
    #[inline]
    fn mul(self, r: Self) -> Self {
        let d = std::array::from_fn(|i| {
            if r.d[i].is_zero() {
                if self.d[i].is_zero() {
                    S::zero()
                } else {
                    self.d[i] * r.v
                }
            } else if self.d[i].is_zero() {
                self.v * r.d[i]
            } else {
                self.d[i] * r.v + self.v * r.d[i]
            }
        });
        Self { v: self.v * r.v, d }
    }
}
impl<S: Scalar> Div for Jet<S> {
    type Output = Self;
    fn div(self, r: Self) -> Self {
        let v = self.v / r.v;
        Self {
            v,
            d: std::array::from_fn(|i| {
                if r.d[i].is_zero() && self.d[i].is_zero() {
                    S::zero()
                } else {
                    (self.d[i] - v * r.d[i]) / r.v
                }
            }),
        }
    }
}
macro_rules! assign {
    ($tr:ident,$fn:ident,$op:tt) => {
        impl<S:Scalar> $tr for Jet<S> {
            #[inline] fn $fn(&mut self,r:Self){*self=*self $op r}
        }
    }
}
assign!(AddAssign,add_assign,+);
assign!(SubAssign,sub_assign,-);
assign!(MulAssign,mul_assign,*);
assign!(DivAssign,div_assign,/);
