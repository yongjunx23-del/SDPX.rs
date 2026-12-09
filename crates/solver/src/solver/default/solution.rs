use super::*;
use crate::{algebra::*, solver::core::SolverStatus};

/// Solution of a standard-form conic program.
#[derive(Debug)]
pub struct DefaultSolution<T> {
    /// primal solution
    pub x: Vec<T>,
    /// dual solution (in dual cone)
    pub z: Vec<T>,
    /// vector of slacks (in primal cone)
    pub s: Vec<T>,
    /// final solver status
    pub status: SolverStatus,
    /// primal objective value
    pub obj_val: T,
    /// dual objective value
    pub obj_val_dual: T,
    /// solve time in seconds
    pub solve_time: f64,
    /// number of iterations
    pub iterations: u32,
    /// primal residual
    pub r_prim: T,
    /// dual residual
    pub r_dual: T,
}

impl<T> DefaultSolution<T>
where
    T: FloatT,
{
    /// Create a new `DefaultSolution` object
    pub fn new(n: usize, m: usize) -> Self {
        let x = vec![T::zero(); n];
        let z = vec![T::zero(); m];
        let s = vec![T::zero(); m];

        Self {
            x,
            z,
            s,
            status: SolverStatus::Unsolved,
            obj_val: T::nan(),
            obj_val_dual: T::nan(),
            solve_time: 0f64,
            iterations: 0,
            r_prim: T::nan(),
            r_dual: T::nan(),
        }
    }
}

impl<T> DefaultSolution<T>
where
    T: FloatT,
{
    /// Map internal variables to the original problem: undo equilibration
    /// and τ (or κ for certificates), then presolve. `variables` is left unscaled.
    fn reconstruct(
        &mut self,
        data: &DefaultProblemData<T>,
        variables: &mut DefaultVariables<T>,
        is_infeasible: bool,
    ) {
        // unscale the variables to get a solution
        // to the internal problem as we solved it
        variables.unscale(data, is_infeasible);

        if let Some(ref presolver) = data.presolver {
            presolver.reverse_presolve(self, variables);
        } else {
            self.x.copy_from(&variables.x);
            self.z.copy_from(&variables.z);
            self.s.copy_from(&variables.s);
        }
    }
}

impl<T> DefaultSolution<T>
where
    T: FloatT,
{
    pub(crate) fn post_process(
        &mut self,
        data: &DefaultProblemData<T>,
        variables: &mut DefaultVariables<T>,
        info: &DefaultInfo<T>,
    ) {
        self.status = info.status;
        let is_infeasible = info.status.is_infeasible();

        if is_infeasible {
            self.obj_val = T::nan();
            self.obj_val_dual = T::nan();
        } else {
            self.obj_val = info.cost_primal;
            self.obj_val_dual = info.cost_dual;
        }

        self.iterations = info.iterations;
        self.r_prim = info.res_primal;
        self.r_dual = info.res_dual;

        self.reconstruct(data, variables, is_infeasible);
    }

    pub(crate) fn dual_jump(
        &mut self,
        data: &DefaultProblemData<T>,
        variables: &DefaultVariables<T>,
    ) -> bool {
        if data.P.nnz() > 0 {
            return false;
        }
        let Some((q, operator)) = &data.jump else {
            return false;
        };
        let mut scratch = variables.copy_of();
        let status = self.status;
        self.status = SolverStatus::Solved;
        self.reconstruct(data, &mut scratch, false);
        self.status = status;
        operator.dual_jump(q, &self.z)
    }

    pub(crate) fn finalize(&mut self, info: &DefaultInfo<T>) {
        self.solve_time = info.solve_time;
    }
}
