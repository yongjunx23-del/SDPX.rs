// ---------------------------------
// termination callback storage
// ---------------------------------

pub trait TerminationCallback<I>: FnMut(&I) -> bool + Send + Sync {}
impl<I, T: FnMut(&I) -> bool + Send + Sync> TerminationCallback<I> for T {}

pub(crate) struct SolverCallbacks<I> {
    /// Optional termination callback.
    pub termination_callback: Option<Box<dyn TerminationCallback<I> + Send + Sync>>,
    /// Iterate checkpoint / restart requests.
    pub checkpoint: crate::solver::core::checkpoint::CheckpointConfig,
}

impl<I> std::fmt::Debug for SolverCallbacks<I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SolverCallbacks")
            .field(
                "termination_callback",
                &self.termination_callback.as_ref().map(|_| "<closure>"),
            )
            .field("checkpoint", &self.checkpoint)
            .finish()
    }
}

impl<I> Default for SolverCallbacks<I> {
    fn default() -> Self {
        Self {
            termination_callback: None,
            checkpoint: Default::default(),
        }
    }
}

impl<I> SolverCallbacks<I>
where
    I: Clone + Sized,
{
    pub(crate) fn check_termination(&mut self, info: &I) -> bool {
        match &mut self.termination_callback {
            Some(f) => f(info),
            None => false,
        }
    }
}
