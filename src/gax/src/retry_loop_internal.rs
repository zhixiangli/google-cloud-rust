// Copyright 2025 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use crate::retry_state::RetryState;
use crate::throttle_result::ThrottleResult;

use super::Result;
use super::backoff_policy::BackoffPolicy;
use super::error::Error;
use super::retry_policy::RetryPolicy;
use super::retry_result::RetryResult;
use super::retry_throttler::RetryThrottler;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};
use std::time::Duration;

enum RetryLoopAttempt {
    // The first attempt
    Initial,
    // (Attempt count, backoff delay, previous error)
    Retry(u32, Duration, Error),
}

impl RetryLoopAttempt {
    fn count(&self) -> u32 {
        match self {
            RetryLoopAttempt::Initial => 0,
            RetryLoopAttempt::Retry(count, _, _) => *count,
        }
    }
}

/// Why a retry loop stopped retrying and returned an error.
///
/// Not part of the public API, subject to change without notice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(not(feature = "_internal-semver"), doc(hidden))]
pub enum RetryStopReason {
    /// The retry policy classified the failure as permanent ([RetryResult::Permanent]).
    Permanent,
    /// The retry policy exhausted its budget on an error ([RetryResult::Exhausted]).
    ///
    /// This reflects the policy return value and does not guarantee that the
    /// underlying error is transient (for example,
    /// [NeverRetry][crate::retry_policy::NeverRetry] and
    /// `AlwaysRetry.with_attempt_limit(1)` return [RetryResult::Exhausted] even
    /// for permanent errors). Callers classifying transience must inspect
    /// [RetryFailure::last_failure].
    PolicyExhausted,
    /// The retry policy exhausted its budget after a retry attempt was throttled
    /// ([ThrottleResult::Exhausted]).
    ThrottleExhausted,
    /// The retry scheduler stopped before dispatching the next attempt because
    /// the remaining time budget was insufficient to continue retrying.
    SchedulerExhausted,
}

/// Per-attempt execution context passed to the operation closure by [RetryLoop::run].
///
/// Not part of the public API, subject to change without notice.
#[derive(Clone, Debug)]
#[non_exhaustive]
#[cfg_attr(not(feature = "_internal-semver"), doc(hidden))]
pub struct RetryAttempt {
    remaining_time: Option<Duration>,
}

impl RetryAttempt {
    fn new(remaining_time: Option<Duration>) -> Self {
        Self { remaining_time }
    }

    /// Returns the remaining time budget for this attempt, if any.
    pub fn remaining_time(&self) -> Option<Duration> {
        self.remaining_time
    }
}

/// The failure outcome of a retry loop, pairing the returned [Error] with the
/// reason the loop stopped.
///
/// Not part of the public API, subject to change without notice.
#[derive(Debug)]
#[non_exhaustive]
#[cfg_attr(not(feature = "_internal-semver"), doc(hidden))]
pub struct RetryFailure {
    stop_reason: RetryStopReason,
    error: Error,
}

impl RetryFailure {
    /// Creates a new [RetryFailure] pairing a [RetryStopReason] with the
    /// returned [Error].
    ///
    /// Not part of the public API, subject to change without notice.
    pub fn new(stop_reason: RetryStopReason, error: Error) -> Self {
        Self { stop_reason, error }
    }

    /// Returns why the retry loop stopped.
    pub fn stop_reason(&self) -> RetryStopReason {
        self.stop_reason
    }

    /// Returns the error produced by the retry loop without unwrapping.
    pub fn error(&self) -> &Error {
        &self.error
    }

    /// Returns the last borrowable failure carried by this retry loop outcome.
    ///
    /// When the loop stopped due to exhaustion ([RetryStopReason::PolicyExhausted],
    /// [RetryStopReason::ThrottleExhausted], or
    /// [RetryStopReason::SchedulerExhausted]), this peels exhaustion wrappers
    /// recognized by [Error::exhausted_cause] (such as
    /// `Error::exhausted(prev_error)` or
    /// `Error::exhausted(LimitedElapsedTimeError)`) and falls back to
    /// [Self::error] if none apply.
    ///
    /// When the loop stopped with [RetryStopReason::Permanent], this returns
    /// [Self::error] directly without unwrapping any exhaustion wrapper that
    /// may have originated from an inner subsystem or custom policy.
    ///
    /// Callers must not pass the returned `&Error` back into an outer retry
    /// policy's retryability check without considering [Self::stop_reason].
    pub fn last_failure(&self) -> &Error {
        match self.stop_reason {
            RetryStopReason::Permanent => &self.error,
            RetryStopReason::PolicyExhausted
            | RetryStopReason::ThrottleExhausted
            | RetryStopReason::SchedulerExhausted => {
                self.error.exhausted_cause().unwrap_or(&self.error)
            }
        }
    }

    /// Consumes this outcome and returns the error produced by the retry loop.
    pub fn into_error(self) -> Error {
        self.error
    }
}

/// Configurable internal retry loop runner.
///
/// Not part of the public API, subject to change without notice.
#[derive(Debug)]
#[non_exhaustive]
#[cfg_attr(not(feature = "_internal-semver"), doc(hidden))]
pub struct RetryLoop<'a> {
    idempotent: bool,
    retry_throttler: Arc<Mutex<dyn RetryThrottler>>,
    retry_policy: Arc<dyn RetryPolicy>,
    backoff_policy: Arc<dyn BackoffPolicy>,
    // Covariant in `'a`, `!Sync`, and `dropck`-dependent on `'a` so future
    // borrowing `FnMut + Send` hooks do not remove `Sync` or introduce new
    // `dropck` restrictions under `_internal-semver`.
    _marker: PhantomData<Box<dyn Send + 'a>>,
}

impl<'a> RetryLoop<'a> {
    /// Creates a new retry loop configured with the given idempotency flag and
    /// retry, throttling, and backoff policies.
    pub fn new(
        idempotent: bool,
        retry_throttler: Arc<Mutex<dyn RetryThrottler>>,
        retry_policy: Arc<dyn RetryPolicy>,
        backoff_policy: Arc<dyn BackoffPolicy>,
    ) -> Self {
        Self {
            idempotent,
            retry_throttler,
            retry_policy,
            backoff_policy,
            _marker: PhantomData,
        }
    }

    /// Runs `inner` until it succeeds, fails permanently, or exhausts the
    /// retry budget, returning a structured [RetryFailure] on error.
    ///
    /// `inner` may be invoked multiple times; any side effects outside the
    /// target service must be idempotent. When calling from an enclosing
    /// `async fn` whose returned future must be `Send`, pass `async move`
    /// closures for `inner` and `sleep`.
    ///
    /// # Errors
    ///
    /// Returns `Err(RetryFailure)` when the retry policy classifies an error as
    /// permanent, exhausts its budget on an error or throttled attempt, or when
    /// the retry scheduler has insufficient remaining time to continue.
    ///
    /// # Panics
    ///
    /// Panics if the `retry_throttler` mutex is poisoned.
    pub async fn run<F, S, Response>(
        self,
        mut inner: F,
        sleep: S,
    ) -> std::result::Result<Response, RetryFailure>
    where
        F: AsyncFnMut(RetryAttempt) -> Result<Response> + Send,
        S: AsyncFn(Duration) -> () + Send,
    {
        let loop_start = tokio::time::Instant::now().into_std();
        let mut attempt = RetryLoopAttempt::Initial;
        loop {
            let mut attempt_count = attempt.count();
            let state = RetryState::new(self.idempotent)
                .set_attempt_count(attempt_count)
                .set_start(loop_start);
            let remaining_time = self.retry_policy.remaining_time(&state);

            if let RetryLoopAttempt::Retry(attempt_count, delay, prev_error) = attempt {
                if remaining_time.is_some_and(|remaining| remaining < delay) {
                    return Err(RetryFailure::new(
                        RetryStopReason::SchedulerExhausted,
                        Error::exhausted(prev_error),
                    ));
                }
                sleep(delay).await;

                if self
                    .retry_throttler
                    .lock()
                    .expect("retry throttler lock is poisoned")
                    .throttle_retry_attempt()
                {
                    // This counts as an error for the purposes of the retry policy.
                    let error = match self.retry_policy.on_throttle(&state, prev_error) {
                        ThrottleResult::Exhausted(e) => {
                            return Err(RetryFailure::new(RetryStopReason::ThrottleExhausted, e));
                        }
                        ThrottleResult::Continue(e) => e,
                    };
                    let delay = self.backoff_policy.on_failure(&state);
                    attempt = RetryLoopAttempt::Retry(attempt_count, delay, error);
                    continue;
                }
            }
            attempt_count += 1;
            let state = state.set_attempt_count(attempt_count);
            match inner(RetryAttempt::new(remaining_time)).await {
                Ok(r) => {
                    self.retry_throttler
                        .lock()
                        .expect("retry throttler lock is poisoned")
                        .on_success();
                    return Ok(r);
                }
                Err(e) => {
                    let flow = self.retry_policy.on_error(&state, e);
                    let delay = self.backoff_policy.on_failure(&state);
                    self.retry_throttler
                        .lock()
                        .expect("retry throttler lock is poisoned")
                        .on_retry_failure(&flow);
                    match flow {
                        RetryResult::Permanent(e) => {
                            return Err(RetryFailure::new(RetryStopReason::Permanent, e));
                        }
                        RetryResult::Exhausted(e) => {
                            return Err(RetryFailure::new(RetryStopReason::PolicyExhausted, e));
                        }
                        RetryResult::Continue(e) => {
                            attempt = RetryLoopAttempt::Retry(attempt_count, delay, e);
                            continue;
                        }
                    }
                }
            };
        }
    }
}

/// Runs the retry loop for a given function.
///
/// This functions calls an inner function as long as (1) the retry policy has
/// not expired, (2) the inner function has not returned a successful request,
/// and (3) the retry throttler allows more calls.
///
/// In between calls the function waits the amount of time prescribed by the
/// backoff policy, using `sleep` to implement any sleep.
pub async fn retry_loop<F, S, Response>(
    mut inner: F,
    sleep: S,
    idempotent: bool,
    retry_throttler: Arc<Mutex<dyn RetryThrottler>>,
    retry_policy: Arc<dyn RetryPolicy>,
    backoff_policy: Arc<dyn BackoffPolicy>,
) -> Result<Response>
where
    F: AsyncFnMut(Option<Duration>) -> Result<Response> + Send,
    S: AsyncFn(Duration) -> () + Send,
{
    RetryLoop::new(idempotent, retry_throttler, retry_policy, backoff_policy)
        .run(
            async move |attempt| inner(attempt.remaining_time()).await,
            sleep,
        )
        .await
        .map_err(RetryFailure::into_error)
}

/// A helper to compute the time remaining in a retry loop, given the attempt
/// timeout and the overall timeout.
pub fn effective_timeout(
    options: &crate::options::RequestOptions,
    remaining_time: Option<Duration>,
) -> Option<Duration> {
    match (options.attempt_timeout(), remaining_time) {
        (None, None) => None,
        (None, Some(t)) => Some(t),
        (Some(t), None) => Some(*t),
        (Some(a), Some(r)) => Some(*std::cmp::min(a, &r)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::{Error, rpc::Code, rpc::Status, rpc::StatusDetails};
    use google_cloud_rpc::model::DebugInfo;
    use std::error::Error as _;
    use test_case::test_case;

    #[test_case(None, None, None)]
    #[test_case(Some(Duration::from_secs(4)), Some(Duration::from_secs(4)), None)]
    #[test_case(Some(Duration::from_secs(4)), None, Some(Duration::from_secs(4)))]
    #[test_case(
        Some(Duration::from_secs(2)),
        Some(Duration::from_secs(2)),
        Some(Duration::from_secs(4))
    )]
    #[test_case(
        Some(Duration::from_secs(2)),
        Some(Duration::from_secs(4)),
        Some(Duration::from_secs(2))
    )]
    fn effective_timeouts(
        want: Option<Duration>,
        remaining: Option<Duration>,
        request: Option<Duration>,
    ) {
        let options = crate::options::RequestOptions::default();
        let options = request.into_iter().fold(options, |mut o, t| {
            o.set_attempt_timeout(t);
            o
        });
        let got = effective_timeout(&options, remaining);
        assert_eq!(want, got);
    }

    #[tokio::test]
    async fn immediate_success() -> anyhow::Result<()> {
        // This test simulates a server immediate returning a successful
        // response.
        let mut call = MockCall::new();
        call.expect_call().once().returning(|_| success());
        let inner = async move |d| call.call(d);

        let mut throttler = MockRetryThrottler::new();
        throttler.expect_on_success().once().return_const(());
        let mut retry_policy = MockRetryPolicy::new();
        retry_policy
            .expect_remaining_time()
            .once()
            .return_const(None);
        let backoff_policy = MockBackoffPolicy::new();
        let sleep = MockSleep::new();

        let backoff = async move |d| sleep.sleep(d).await;
        let response = retry_loop(
            inner,
            backoff,
            true,
            to_retry_throttler(throttler),
            to_retry_policy(retry_policy),
            to_backoff_policy(backoff_policy),
        )
        .await?;
        assert_eq!(response, "success");
        Ok(())
    }

    #[tokio::test]
    async fn immediate_failure() -> anyhow::Result<()> {
        // This test simulates a server responding with an immediate and
        // permanent error.
        let mut call = MockCall::new();
        call.expect_call().once().returning(|_| permanent());
        let inner = async move |d| call.call(d);

        let mut throttler = MockRetryThrottler::new();
        throttler.expect_on_retry_failure().once().return_const(());
        let mut retry_policy = MockRetryPolicy::new();
        retry_policy
            .expect_remaining_time()
            .once()
            .return_const(None);
        retry_policy
            .expect_on_error()
            .once()
            .returning(|_, e| RetryResult::Permanent(e));
        let mut backoff_policy = MockBackoffPolicy::new();
        backoff_policy
            .expect_on_failure()
            .once()
            .return_const(Duration::from_secs(0));
        let sleep = MockSleep::new();

        let backoff = async move |d| sleep.sleep(d).await;
        let response = retry_loop(
            inner,
            backoff,
            true,
            to_retry_throttler(throttler),
            to_retry_policy(retry_policy),
            to_backoff_policy(backoff_policy),
        )
        .await;
        assert!(response.is_err(), "{response:?}");
        Ok(())
    }

    #[test_case(true)]
    #[test_case(false)]
    #[tokio::test]
    async fn retry_success(expected_idempotency: bool) -> anyhow::Result<()> {
        // This test simulates a server responding with two transient errors and
        // then with a successful response.
        let mut call_seq = mockall::Sequence::new();
        let mut call = MockCall::new();
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .withf(|got| got == &Some(Duration::from_secs(3)))
            .returning(|_| transient());
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .withf(|got| got == &Some(Duration::from_secs(2)))
            .returning(|_| transient());
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .withf(|got| got == &Some(Duration::from_secs(1)))
            .returning(|_| success());
        let inner = async move |d| call.call(d);

        let mut throttler_seq = mockall::Sequence::new();
        let mut throttler = MockRetryThrottler::new();
        throttler
            .expect_on_retry_failure()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(());
        throttler
            .expect_throttle_retry_attempt()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(false);
        throttler
            .expect_on_retry_failure()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(());
        throttler
            .expect_throttle_retry_attempt()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(false);
        throttler
            .expect_on_success()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(());

        // Take the opportunity to verify the right values are provided to the
        // backoff policy and the remaining time.
        let mut retry_seq = mockall::Sequence::new();
        let mut retry_policy = MockRetryPolicy::new();
        retry_policy
            .expect_remaining_time()
            .once()
            .in_sequence(&mut retry_seq)
            .return_const(Some(Duration::from_secs(3)));
        retry_policy
            .expect_remaining_time()
            .once()
            .in_sequence(&mut retry_seq)
            .return_const(Some(Duration::from_secs(2)));
        retry_policy
            .expect_remaining_time()
            .once()
            .in_sequence(&mut retry_seq)
            .return_const(Some(Duration::from_secs(1)));
        retry_policy
            .expect_on_error()
            .times(2)
            .withf(move |state, _| state.idempotent == expected_idempotency)
            .returning(|_, e| RetryResult::Continue(e));

        let mut backoff_seq = mockall::Sequence::new();
        let mut backoff_policy = MockBackoffPolicy::new();
        let mut sleep_seq = mockall::Sequence::new();
        let mut sleep = MockSleep::new();

        for d in 1..=2 {
            backoff_policy
                .expect_on_failure()
                .once()
                .in_sequence(&mut backoff_seq)
                .return_const(Duration::from_millis(d));
            sleep
                .expect_sleep()
                .once()
                .in_sequence(&mut sleep_seq)
                .withf(move |got| got == &Duration::from_millis(d))
                .returning(|_| Box::pin(async {}));
        }

        let backoff = async move |d| sleep.sleep(d).await;
        let response = retry_loop(
            inner,
            backoff,
            expected_idempotency,
            to_retry_throttler(throttler),
            to_retry_policy(retry_policy),
            to_backoff_policy(backoff_policy),
        )
        .await;
        assert!(matches!(&response, Ok(s) if s == "success"), "{response:?}");
        Ok(())
    }

    #[tokio::test]
    async fn too_many_transients() -> anyhow::Result<()> {
        // This test simulates a server responding with two transient errors
        // and the retry policy stops after the second attempt.
        const ERRORS: usize = 3;
        let mut call_seq = mockall::Sequence::new();
        let mut call = MockCall::new();
        for i in 0..ERRORS {
            call.expect_call()
                .once()
                .withf(|d| d.is_none())
                .in_sequence(&mut call_seq)
                .returning(move |_| numbered_transient(i));
        }
        let inner = async move |d| call.call(d);

        let mut throttler_seq = mockall::Sequence::new();
        let mut throttler = MockRetryThrottler::new();
        for _ in 0..ERRORS - 1 {
            throttler
                .expect_on_retry_failure()
                .once()
                .in_sequence(&mut throttler_seq)
                .return_const(());
            throttler
                .expect_throttle_retry_attempt()
                .once()
                .in_sequence(&mut throttler_seq)
                .return_const(false);
        }
        throttler
            .expect_on_retry_failure()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(());

        let mut retry_policy = MockRetryPolicy::new();
        retry_policy
            .expect_remaining_time()
            .times(ERRORS)
            .return_const(None);
        let mut retry_seq = mockall::Sequence::new();
        retry_policy
            .expect_on_error()
            .times(ERRORS - 1)
            .in_sequence(&mut retry_seq)
            .returning(|_, e| RetryResult::Continue(e));
        retry_policy
            .expect_on_error()
            .once()
            .in_sequence(&mut retry_seq)
            .returning(|_, e| RetryResult::Exhausted(e));
        let mut backoff_policy = MockBackoffPolicy::new();
        backoff_policy
            .expect_on_failure()
            .times(ERRORS)
            .return_const(Duration::from_secs(0));

        let mut sleep = MockSleep::new();
        sleep
            .expect_sleep()
            .times(ERRORS - 1)
            .returning(|_| Box::pin(async {}));

        let backoff = async move |d| sleep.sleep(d).await;
        let response = retry_loop(
            inner,
            backoff,
            true,
            to_retry_throttler(throttler),
            to_retry_policy(retry_policy),
            to_backoff_policy(backoff_policy),
        )
        .await;
        let err = response.unwrap_err();
        let status = err.status().unwrap();
        let detail = status.details.first().unwrap();
        assert!(
            matches!(detail, StatusDetails::DebugInfo(e) if e.detail == format!("count={}", ERRORS - 1) ),
            "{status:?}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn transient_then_permanent() -> anyhow::Result<()> {
        // This test simulates a server responding with a transient errors
        // and then a permanent error. The retry loop should stop on the second
        // error.
        let mut call_seq = mockall::Sequence::new();
        let mut call = MockCall::new();
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| transient());
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| permanent());
        let inner = async move |d| call.call(d);

        let mut throttler_seq = mockall::Sequence::new();
        let mut throttler = MockRetryThrottler::new();
        throttler
            .expect_on_retry_failure()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(());
        throttler
            .expect_throttle_retry_attempt()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(false);
        throttler
            .expect_on_retry_failure()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(());

        let mut retry_policy = MockRetryPolicy::new();
        retry_policy
            .expect_remaining_time()
            .times(2)
            .return_const(None);
        let mut retry_seq = mockall::Sequence::new();
        retry_policy
            .expect_on_error()
            .once()
            .in_sequence(&mut retry_seq)
            .returning(|_, e| RetryResult::Continue(e));
        retry_policy
            .expect_on_error()
            .once()
            .in_sequence(&mut retry_seq)
            .returning(|_, e| RetryResult::Permanent(e));
        let mut backoff_policy = MockBackoffPolicy::new();
        backoff_policy
            .expect_on_failure()
            .times(2)
            .return_const(Duration::from_secs(0));

        let mut sleep = MockSleep::new();
        sleep
            .expect_sleep()
            .once()
            .returning(|_| Box::pin(async {}));

        let backoff = async move |d| sleep.sleep(d).await;
        let response = retry_loop(
            inner,
            backoff,
            true,
            to_retry_throttler(throttler),
            to_retry_policy(retry_policy),
            to_backoff_policy(backoff_policy),
        )
        .await;
        assert!(response.is_err(), "{response:?}");
        Ok(())
    }

    #[tokio::test]
    async fn throttle_then_success() -> anyhow::Result<()> {
        // This test simulates a server responding with two transient errors and
        // then with a successful response.
        let mut call_seq = mockall::Sequence::new();
        let mut call = MockCall::new();
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| transient());
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| success());
        let inner = async move |d| call.call(d);

        let mut throttler_seq = mockall::Sequence::new();
        let mut throttler = MockRetryThrottler::new();
        throttler
            .expect_on_retry_failure()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(());
        // Skip one request ..
        throttler
            .expect_throttle_retry_attempt()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(true);
        throttler
            .expect_throttle_retry_attempt()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(false);
        throttler
            .expect_on_success()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(());

        let mut retry_seq = mockall::Sequence::new();
        let mut retry_policy = MockRetryPolicy::new();
        retry_policy
            .expect_remaining_time()
            .times(3)
            .return_const(None);
        retry_policy
            .expect_on_error()
            .once()
            .in_sequence(&mut retry_seq)
            .returning(|_, e| RetryResult::Continue(e));
        retry_policy
            .expect_on_throttle()
            .once()
            .in_sequence(&mut retry_seq)
            .returning(|_, e| ThrottleResult::Continue(e));

        let mut backoff_policy = MockBackoffPolicy::new();
        backoff_policy
            .expect_on_failure()
            .times(2)
            .return_const(Duration::from_secs(0));

        let mut sleep = MockSleep::new();
        sleep
            .expect_sleep()
            .times(2)
            .returning(|_| Box::pin(async {}));

        let backoff = async move |d| sleep.sleep(d).await;
        let response = retry_loop(
            inner,
            backoff,
            true,
            to_retry_throttler(throttler),
            to_retry_policy(retry_policy),
            to_backoff_policy(backoff_policy),
        )
        .await;
        assert!(matches!(&response, Ok(s) if s == "success"), "{response:?}");
        Ok(())
    }

    #[tokio::test]
    async fn throttle_and_retry_policy_stops_loop() -> anyhow::Result<()> {
        // This test simulates a server responding with a transient error, and
        // the retry attempt is throttled, and then the retry loop stops the
        // loop.
        let mut call = MockCall::new();
        call.expect_call().once().returning(|_| transient());
        let inner = async move |d| call.call(d);

        let mut throttler_seq = mockall::Sequence::new();
        let mut throttler = MockRetryThrottler::new();
        throttler
            .expect_on_retry_failure()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(());
        // Skip one request ..
        throttler
            .expect_throttle_retry_attempt()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(true);

        let mut retry_seq = mockall::Sequence::new();
        let mut retry_policy = MockRetryPolicy::new();
        retry_policy
            .expect_remaining_time()
            .times(2)
            .return_const(None);
        retry_policy
            .expect_on_error()
            .once()
            .in_sequence(&mut retry_seq)
            .returning(|_, e| RetryResult::Continue(e));
        retry_policy
            .expect_on_throttle()
            .once()
            .in_sequence(&mut retry_seq)
            .returning(|_, e| ThrottleResult::Exhausted(e));

        let mut backoff_policy = MockBackoffPolicy::new();
        backoff_policy
            .expect_on_failure()
            .once()
            .return_const(Duration::from_secs(0));

        let mut sleep = MockSleep::new();
        sleep
            .expect_sleep()
            .once()
            .returning(|_| Box::pin(async {}));

        let backoff = async move |d| sleep.sleep(d).await;
        let response = retry_loop(
            inner,
            backoff,
            true,
            to_retry_throttler(throttler),
            to_retry_policy(retry_policy),
            to_backoff_policy(backoff_policy),
        )
        .await;
        assert!(
            matches!(&response, Err(e) if e.status() == transient().unwrap_err().status()),
            "{response:?}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn no_sleep_past_overall_timeout() -> anyhow::Result<()> {
        // This test simulates a server responding with a transient error. The
        // backoff policy wants to sleep for longer than the overall timeout. No
        // sleeps should be performed. The loop should terminate with a
        // `timeout` error.
        let mut seq = mockall::Sequence::new();
        let mut call = MockCall::new();
        let mut throttler = MockRetryThrottler::new();
        let mut retry_policy = MockRetryPolicy::new();
        let mut backoff_policy = MockBackoffPolicy::new();
        let sleep = MockSleep::new();

        // Calculate the attempt deadline
        retry_policy
            .expect_remaining_time()
            .once()
            .in_sequence(&mut seq)
            .return_const(Duration::from_millis(100));

        // Simulate a call to the server, responding with a transient error.
        call.expect_call()
            .once()
            .in_sequence(&mut seq)
            .returning(|_| transient());

        // The retry policy says we should retry this error.
        retry_policy
            .expect_on_error()
            .once()
            .in_sequence(&mut seq)
            .returning(|_, e| RetryResult::Continue(e));

        // The backoff policy wants to sleep for longer than the overall timeout.
        backoff_policy
            .expect_on_failure()
            .once()
            .in_sequence(&mut seq)
            .return_const(Duration::from_secs(10));

        // The throttler processes the result of the attempt.
        throttler
            .expect_on_retry_failure()
            .once()
            .in_sequence(&mut seq)
            .return_const(());

        // We recalculate how much time is left in the operation. This is
        // compared against the delay returned by the backoff policy.
        retry_policy
            .expect_remaining_time()
            .once()
            .in_sequence(&mut seq)
            .return_const(Duration::from_millis(100));

        // There is not enough time left to sleep, and make another attempt, so
        // the retry loop is terminated.

        let inner = async move |d| call.call(d);
        let backoff = async move |d| sleep.sleep(d).await;
        let response = retry_loop(
            inner,
            backoff,
            true,
            to_retry_throttler(throttler),
            to_retry_policy(retry_policy),
            to_backoff_policy(backoff_policy),
        )
        .await;
        let err = response.expect_err("retry loop should terminate");
        assert!(err.is_exhausted(), "{err:?}");
        // Confirm that we expose the last seen status from the operation
        let got = err
            .source()
            .and_then(|e| e.downcast_ref::<Error>())
            .and_then(|e| e.status());
        assert_eq!(got, Some(&transient_status()), "{err:?}");
        Ok(())
    }

    #[tokio::test]
    async fn no_sleep_past_overall_timeout_after_throttle() -> anyhow::Result<()> {
        // This test simulates a server responding with a transient error. There
        // is no immediate backoff. The retry throttler then decides we should
        // backoff again before making another request. This time, the backoff
        // policy wants to sleep for longer than the overall timeout. No sleeps
        // should be performed. The loop should terminate with a `timeout`
        // error.
        let mut seq = mockall::Sequence::new();
        let mut call = MockCall::new();
        let mut throttler = MockRetryThrottler::new();
        let mut retry_policy = MockRetryPolicy::new();
        let mut backoff_policy = MockBackoffPolicy::new();
        let mut sleep = MockSleep::new();

        // Calculate the attempt deadline
        retry_policy
            .expect_remaining_time()
            .once()
            .in_sequence(&mut seq)
            .return_const(Duration::from_millis(100));

        // Simulate a call to the server, responding with a transient error.
        call.expect_call()
            .once()
            .in_sequence(&mut seq)
            .returning(|_| transient());

        // The retry policy says we should retry this error.
        retry_policy
            .expect_on_error()
            .once()
            .in_sequence(&mut seq)
            .returning(|_, e| RetryResult::Continue(e));

        // The backoff policy returns an instantaneous sleep.
        backoff_policy
            .expect_on_failure()
            .once()
            .in_sequence(&mut seq)
            .return_const(Duration::ZERO);

        // The throttler processes the result of the attempt.
        throttler
            .expect_on_retry_failure()
            .once()
            .in_sequence(&mut seq)
            .return_const(());

        // We recalculate how much time is left in the operation. This is
        // compared against the delay returned by the backoff policy.
        retry_policy
            .expect_remaining_time()
            .once()
            .in_sequence(&mut seq)
            .return_const(Duration::from_millis(100));

        // There is enough time, so we perform the (instantaneous) sleep
        sleep
            .expect_sleep()
            .once()
            .in_sequence(&mut seq)
            .withf(move |got| got == &Duration::ZERO)
            .returning(|_| Box::pin(async {}));

        // In the second attempt, the throttler kicks in. It tells us to backoff
        // before sending this request out.
        throttler
            .expect_throttle_retry_attempt()
            .once()
            .in_sequence(&mut seq)
            .return_const(true);

        // The retry policy decides to continue the retry loop.
        retry_policy
            .expect_on_throttle()
            .once()
            .in_sequence(&mut seq)
            .returning(|_, e| ThrottleResult::Continue(e));

        // The backoff policy wants to sleep for longer than the overall timeout.
        backoff_policy
            .expect_on_failure()
            .once()
            .in_sequence(&mut seq)
            .return_const(Duration::from_secs(10));

        // We recalculate how much time is left in the operation. This is
        // compared against the delay returned by the backoff policy.
        retry_policy
            .expect_remaining_time()
            .once()
            .in_sequence(&mut seq)
            .return_const(Duration::from_millis(100));

        // There is not enough time left to sleep, and make another attempt, so
        // the retry loop is terminated.

        let inner = async move |d| call.call(d);
        let backoff = async move |d| sleep.sleep(d).await;
        let response = retry_loop(
            inner,
            backoff,
            true,
            to_retry_throttler(throttler),
            to_retry_policy(retry_policy),
            to_backoff_policy(backoff_policy),
        )
        .await;
        let err = response.expect_err("retry loop should terminate");
        assert!(err.is_exhausted(), "{err:?}");
        // Confirm that we expose the last seen status from the operation
        let got = err
            .source()
            .and_then(|e| e.downcast_ref::<Error>())
            .and_then(|e| e.status());
        assert_eq!(got, Some(&transient_status()), "{err:?}");
        Ok(())
    }

    fn success() -> Result<String> {
        Ok("success".into())
    }

    fn transient_status() -> Status {
        Status::default()
            .set_code(Code::Unavailable)
            .set_message("try-again")
    }

    fn transient() -> Result<String> {
        Err(Error::service(transient_status()))
    }

    fn numbered_transient(i: usize) -> Result<String> {
        Err(Error::service(transient_status().set_details([
            StatusDetails::DebugInfo(DebugInfo::new().set_detail(format!("count={i}"))),
        ])))
    }

    fn permanent() -> Result<String> {
        let status = Status::default()
            .set_code(Code::PermissionDenied)
            .set_message("uh-oh");
        Err(Error::service(status))
    }

    fn to_retry_throttler(mock: MockRetryThrottler) -> Arc<Mutex<dyn RetryThrottler>> {
        Arc::new(Mutex::new(mock))
    }

    fn to_retry_policy(mock: MockRetryPolicy) -> Arc<dyn RetryPolicy> {
        Arc::new(mock)
    }

    fn to_backoff_policy(mock: MockBackoffPolicy) -> Arc<dyn BackoffPolicy> {
        Arc::new(mock)
    }

    trait Call {
        fn call(&self, d: Option<Duration>) -> Result<String>;
    }

    mockall::mock! {
        Call {}
        impl Call for Call {
            fn call(&self, d: Option<Duration>) -> Result<String>;
        }
    }

    trait Sleep {
        fn sleep(&self, d: Duration) -> impl Future<Output = ()>;
    }

    mockall::mock! {
        Sleep {}
        impl Sleep for Sleep {
            fn sleep(&self, d: Duration) -> impl Future<Output = ()> + Send;
        }
    }

    mockall::mock! {
        #[derive(Debug)]
        RetryPolicy {}
        impl RetryPolicy for RetryPolicy {
            fn on_error(&self,       state: &RetryState, error: Error) -> RetryResult;
            fn on_throttle(&self,    state: &RetryState, error: Error) -> ThrottleResult;
            fn remaining_time(&self, state: &RetryState) -> Option<Duration>;
        }
        impl std::clone::Clone for RetryPolicy {
            fn clone(&self) -> Self;
        }
    }

    mockall::mock! {
        #[derive(Debug)]
        BackoffPolicy {}
        impl BackoffPolicy for BackoffPolicy {
            fn on_failure(&self, state: &RetryState) -> Duration;
        }
    }

    mockall::mock! {
        #[derive(Debug)]
        RetryThrottler {}
        impl RetryThrottler for RetryThrottler {
            fn throttle_retry_attempt(&self) -> bool;
            fn on_retry_failure(&mut self, error: &RetryResult);
            fn on_success(&mut self);
        }
    }

    #[derive(Debug)]
    struct CustomWrapper(Error);

    impl std::fmt::Display for CustomWrapper {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "custom wrapper: {}", self.0)
        }
    }

    impl std::error::Error for CustomWrapper {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            Some(&self.0)
        }
    }

    /// Test decorator mirroring non-forwarding decorators (such as
    /// `RetryRedirect`) that omit `remaining_time()` while delegating
    /// `on_error` and `on_throttle`. This exercises `LimitedElapsedTime::on_throttle`
    /// expiry inside the retry loop without relying on `remaining == delay`
    /// scheduler fallthrough.
    #[derive(Debug)]
    struct NoRemainingTime<P>(P);

    impl<P: RetryPolicy> RetryPolicy for NoRemainingTime<P> {
        fn on_error(&self, state: &RetryState, error: Error) -> RetryResult {
            self.0.on_error(state, error)
        }

        fn on_throttle(&self, state: &RetryState, error: Error) -> ThrottleResult {
            self.0.on_throttle(state, error)
        }
    }

    fn transient_auth() -> Error {
        Error::authentication(crate::error::CredentialsError::from_msg(
            true,
            "transient-token-503",
        ))
    }

    #[test]
    fn outcome_types_implement_expected_traits() {
        fn assert_covariant<'a>(r: RetryLoop<'static>) -> RetryLoop<'a> {
            r
        }
        let _ = assert_covariant;

        static_assertions::assert_impl_all!(RetryLoop<'static>: Send, Unpin, std::fmt::Debug);
        static_assertions::assert_not_impl_any!(RetryLoop<'static>: Sync, Clone, Copy);
        static_assertions::assert_impl_all!(RetryAttempt: Send, Sync, Unpin, Clone, std::fmt::Debug);
        static_assertions::assert_not_impl_any!(RetryAttempt: Copy);
        static_assertions::assert_impl_all!(RetryFailure: Send, Sync, Unpin, std::fmt::Debug);
        static_assertions::assert_impl_all!(
            RetryStopReason: Send,
            Sync,
            Unpin,
            Clone,
            Copy,
            PartialEq,
            Eq,
            std::hash::Hash,
            std::fmt::Debug
        );
    }

    fn assert_send<T: Send>(_: &T) {}

    async fn outer_retry_loop_run_caller(
        expected: &str,
        fail_permanently: bool,
        retry_throttler: Arc<Mutex<dyn RetryThrottler>>,
        retry_policy: Arc<dyn RetryPolicy>,
        backoff_policy: Arc<dyn BackoffPolicy>,
    ) -> std::result::Result<String, RetryFailure> {
        let owned = expected.to_string();
        // Exercise both `AsyncFnMut` state mutation and `Send + !Sync` capture
        // (`&mut Cell<u32>` is `Send`, whereas `Cell<u32>` is `!Sync`).
        let mut non_sync_counter = std::cell::Cell::new(0_u32);
        let inner = async move |attempt: RetryAttempt| {
            *non_sync_counter.get_mut() += 1;
            let count = *non_sync_counter.get_mut();
            let _ = attempt.remaining_time();
            tokio::task::yield_now().await;
            if fail_permanently {
                permanent()
            } else {
                Ok(format!("{owned}:{count}"))
            }
        };
        let sleep = async move |d: Duration| tokio::time::sleep(d).await;
        RetryLoop::new(true, retry_throttler, retry_policy, backoff_policy)
            .run(inner, sleep)
            .await
    }

    async fn outer_legacy_retry_loop_caller(
        expected: &str,
        retry_throttler: Arc<Mutex<dyn RetryThrottler>>,
        retry_policy: Arc<dyn RetryPolicy>,
        backoff_policy: Arc<dyn BackoffPolicy>,
    ) -> Result<String> {
        let owned = expected.to_string();
        let mut non_sync_counter = std::cell::Cell::new(0_u32);
        let inner = async move |_remaining: Option<Duration>| {
            *non_sync_counter.get_mut() += 1;
            let count = *non_sync_counter.get_mut();
            tokio::task::yield_now().await;
            Ok(format!("{owned}:{count}"))
        };
        let sleep = async move |d: Duration| tokio::time::sleep(d).await;
        retry_loop(
            inner,
            sleep,
            true,
            retry_throttler,
            retry_policy,
            backoff_policy,
        )
        .await
    }

    #[tokio::test]
    async fn retry_loop_run_future_is_send() {
        let throttler: Arc<Mutex<dyn RetryThrottler>> =
            Arc::new(Mutex::new(crate::retry_throttler::NeverThrottle));
        let policy: Arc<dyn RetryPolicy> = Arc::new(crate::retry_policy::Aip194Strict);
        let backoff: Arc<dyn BackoffPolicy> =
            Arc::new(crate::exponential_backoff::ExponentialBackoff::default());

        let fut_ok = outer_retry_loop_run_caller(
            "ok",
            false,
            throttler.clone(),
            policy.clone(),
            backoff.clone(),
        );
        assert_send(&fut_ok);
        let res = fut_ok.await.expect("immediate success");
        assert_eq!(res, "ok:1");

        let fut_err = outer_retry_loop_run_caller(
            "unused",
            true,
            throttler.clone(),
            policy.clone(),
            backoff.clone(),
        );
        assert_send(&fut_err);
        let failure = fut_err.await.expect_err("permanent failure");
        assert_eq!(failure.stop_reason(), RetryStopReason::Permanent);

        let legacy_fut = outer_legacy_retry_loop_caller(
            "legacy-ok",
            throttler.clone(),
            policy.clone(),
            backoff.clone(),
        );
        assert_send(&legacy_fut);
        assert_eq!(legacy_fut.await.expect("legacy success"), "legacy-ok:1");

        // Verify spawning onto the Tokio runtime works for both success and failure.
        let spawned_ok = tokio::spawn(async move {
            RetryLoop::new(true, throttler, policy, backoff)
                .run(
                    async move |_attempt| Ok::<_, Error>("spawned".to_string()),
                    async move |d| tokio::time::sleep(d).await,
                )
                .await
        })
        .await
        .expect("spawned task should not panic")
        .expect("spawned loop should succeed");
        assert_eq!(spawned_ok, "spawned");
    }

    #[tokio::test(start_paused = true)]
    async fn last_failure_survives_throttled_expiry() {
        use crate::retry_policy::{AlwaysRetry, LimitedElapsedTimeError, RetryPolicyExt};

        let mut call = MockCall::new();
        call.expect_call()
            .once()
            .returning(|_| Err(transient_auth()));
        let inner = async move |attempt: RetryAttempt| call.call(attempt.remaining_time());

        let mut throttler = MockRetryThrottler::new();
        throttler.expect_on_retry_failure().once().return_const(());
        throttler
            .expect_throttle_retry_attempt()
            .once()
            .return_const(true);

        let mut backoff_policy = MockBackoffPolicy::new();
        backoff_policy
            .expect_on_failure()
            .once()
            .return_const(Duration::from_secs(1));

        let retry_policy: Arc<dyn RetryPolicy> = Arc::new(NoRemainingTime(
            AlwaysRetry.with_time_limit(Duration::from_secs(1)),
        ));
        let sleep = async move |d| tokio::time::sleep(d).await;

        let failure = RetryLoop::new(
            true,
            to_retry_throttler(throttler),
            retry_policy,
            to_backoff_policy(backoff_policy),
        )
        .run(inner, sleep)
        .await
        .expect_err("throttled expiry should fail");

        assert_eq!(failure.stop_reason(), RetryStopReason::ThrottleExhausted);
        assert!(failure.error().is_exhausted(), "{failure:?}");
        assert!(
            failure
                .error()
                .to_string()
                .contains("retry policy is exhausted after 1s"),
            "{}",
            failure.error()
        );
        assert!(failure.error().status().is_none(), "{failure:?}");
        assert!(failure.error().http_status_code().is_none(), "{failure:?}");

        let let_err = failure
            .error()
            .source()
            .and_then(|s| s.downcast_ref::<LimitedElapsedTimeError>())
            .expect("outer source should remain LimitedElapsedTimeError");
        assert_eq!(let_err.maximum_duration(), Duration::from_secs(1));
        assert!(
            let_err
                .source()
                .and_then(|s| s.downcast_ref::<Error>())
                .is_some(),
            "{let_err:?}"
        );

        let last = failure.last_failure();
        assert!(last.is_authentication(), "{last:?}");
        assert!(last.is_transient_and_before_rpc(), "{last:?}");
        let cred = last
            .source()
            .and_then(|s| s.downcast_ref::<crate::error::CredentialsError>())
            .expect("last_failure should keep CredentialsError source");
        assert!(cred.is_transient(), "{cred:?}");
        assert!(cred.to_string().contains("transient-token-503"), "{cred}");

        let cause = failure
            .error()
            .exhausted_cause()
            .expect("exhausted_cause should unwrap LimitedElapsedTimeError");
        assert!(std::ptr::eq(cause, last));

        let returned = failure.into_error();
        assert!(returned.is_exhausted(), "{returned:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn scheduler_proactive_exhaustion_after_failure() {
        let mut headers = http::HeaderMap::new();
        headers.insert(
            "x-guploader-uploadid",
            http::HeaderValue::from_static("id1"),
        );
        let expected_headers = headers.clone();

        let mut call = MockCall::new();
        call.expect_call()
            .once()
            .withf(|d| d == &Some(Duration::from_millis(100)))
            .returning(move |_| {
                Err(Error::service_full(
                    transient_status(),
                    Some(503),
                    Some(headers.clone()),
                    Some(Box::new(wkt::TimestampError::OutOfRange)),
                ))
            });

        let mut throttler = MockRetryThrottler::new();
        throttler.expect_on_retry_failure().once().return_const(());

        let mut retry_policy = MockRetryPolicy::new();
        retry_policy
            .expect_remaining_time()
            .times(2)
            .return_const(Duration::from_millis(100));
        retry_policy
            .expect_on_error()
            .once()
            .returning(|_, e| RetryResult::Continue(e));

        let mut backoff_policy = MockBackoffPolicy::new();
        backoff_policy
            .expect_on_failure()
            .once()
            .return_const(Duration::from_secs(10));

        let sleep = MockSleep::new();
        let inner = async move |attempt: RetryAttempt| call.call(attempt.remaining_time());
        let backoff = async move |d| sleep.sleep(d).await;

        let failure = RetryLoop::new(
            true,
            to_retry_throttler(throttler),
            to_retry_policy(retry_policy),
            to_backoff_policy(backoff_policy),
        )
        .run(inner, backoff)
        .await
        .expect_err("scheduler exhaustion should fail");

        assert_eq!(failure.stop_reason(), RetryStopReason::SchedulerExhausted);
        assert!(failure.error().is_exhausted(), "{failure:?}");
        // Existing outer Error metadata accessors remain unchanged.
        assert!(failure.error().status().is_none(), "{failure:?}");
        assert!(failure.error().http_status_code().is_none(), "{failure:?}");
        assert!(failure.error().http_headers().is_none(), "{failure:?}");

        let via_source = failure
            .error()
            .source()
            .and_then(|s| s.downcast_ref::<Error>())
            .expect("source should remain the inner Error");
        assert_eq!(via_source.status(), Some(&transient_status()));
        assert_eq!(via_source.http_status_code(), Some(503));
        assert_eq!(via_source.http_headers(), Some(&expected_headers));

        let last = failure.last_failure();
        assert!(std::ptr::eq(last, via_source));
        assert_eq!(last.status(), Some(&transient_status()));
        assert_eq!(last.http_status_code(), Some(503));
        assert_eq!(last.http_headers(), Some(&expected_headers));
        assert!(matches!(
            last.source()
                .and_then(|s| s.downcast_ref::<wkt::TimestampError>()),
            Some(wkt::TimestampError::OutOfRange)
        ));
        assert!(
            failure.error().to_string().contains("try-again"),
            "{}",
            failure.error()
        );
        let converted = failure.into_error();
        assert!(converted.is_exhausted(), "{converted:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn scheduler_proactive_exhaustion_after_throttle() {
        let mut headers = http::HeaderMap::new();
        headers.insert("retry-after", http::HeaderValue::from_static("5"));
        let expected_headers = headers.clone();
        let payload = bytes::Bytes::from_static(b"service unavailable");
        let expected_payload = payload.clone();

        let mut call = MockCall::new();
        call.expect_call()
            .once()
            .returning(move |_| Err(Error::http(503, headers.clone(), payload.clone())));

        let mut throttler_seq = mockall::Sequence::new();
        let mut throttler = MockRetryThrottler::new();
        throttler
            .expect_on_retry_failure()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(());
        throttler
            .expect_throttle_retry_attempt()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(true);

        let mut retry_policy = MockRetryPolicy::new();
        retry_policy
            .expect_remaining_time()
            .times(3)
            .return_const(Duration::from_millis(100));
        retry_policy
            .expect_on_error()
            .once()
            .returning(|_, e| RetryResult::Continue(e));
        retry_policy
            .expect_on_throttle()
            .once()
            .returning(|_, e| ThrottleResult::Continue(e));

        let mut backoff_seq = mockall::Sequence::new();
        let mut backoff_policy = MockBackoffPolicy::new();
        backoff_policy
            .expect_on_failure()
            .once()
            .in_sequence(&mut backoff_seq)
            .return_const(Duration::ZERO);
        backoff_policy
            .expect_on_failure()
            .once()
            .in_sequence(&mut backoff_seq)
            .return_const(Duration::from_secs(10));

        let mut sleep = MockSleep::new();
        sleep
            .expect_sleep()
            .once()
            .withf(|d| d == &Duration::ZERO)
            .returning(|_| Box::pin(async {}));

        let inner = async move |attempt: RetryAttempt| call.call(attempt.remaining_time());
        let backoff = async move |d| sleep.sleep(d).await;

        let failure = RetryLoop::new(
            true,
            to_retry_throttler(throttler),
            to_retry_policy(retry_policy),
            to_backoff_policy(backoff_policy),
        )
        .run(inner, backoff)
        .await
        .expect_err("scheduler exhaustion after throttle should fail");

        assert_eq!(failure.stop_reason(), RetryStopReason::SchedulerExhausted);
        assert!(failure.error().is_exhausted(), "{failure:?}");
        let last = failure.last_failure();
        assert_eq!(last.http_status_code(), Some(503));
        assert_eq!(last.http_headers(), Some(&expected_headers));
        assert_eq!(last.http_payload(), Some(&expected_payload));
    }

    #[tokio::test(start_paused = true)]
    async fn direct_permanent_and_policy_exhausted_not_wrapped() {
        use crate::retry_policy::{Aip194Strict, NeverRetry, RetryPolicyExt};

        let zero_backoff = || {
            let mut b = MockBackoffPolicy::new();
            b.expect_on_failure().returning(|_| Duration::ZERO);
            to_backoff_policy(b)
        };
        let never_throttle = || -> Arc<Mutex<dyn RetryThrottler>> {
            Arc::new(Mutex::new(crate::retry_throttler::NeverThrottle))
        };

        // 1. Direct RetryResult::Permanent (Aip194Strict on PermissionDenied).
        let failure = RetryLoop::new(
            true,
            never_throttle(),
            Arc::new(Aip194Strict),
            zero_backoff(),
        )
        .run(
            async move |_| permanent(),
            async move |d| tokio::time::sleep(d).await,
        )
        .await
        .expect_err("permanent error should fail");
        assert_eq!(failure.stop_reason(), RetryStopReason::Permanent);
        assert!(!failure.error().is_exhausted(), "{failure:?}");
        assert!(failure.error().exhausted_cause().is_none(), "{failure:?}");
        assert!(std::ptr::eq(failure.last_failure(), failure.error()));
        assert_eq!(
            failure.last_failure().status().map(|s| s.code),
            Some(Code::PermissionDenied)
        );

        // 2. Direct RetryResult::Exhausted from NeverRetry (transient and permanent).
        let failure = RetryLoop::new(true, never_throttle(), Arc::new(NeverRetry), zero_backoff())
            .run(
                async move |_| transient(),
                async move |d| tokio::time::sleep(d).await,
            )
            .await
            .expect_err("NeverRetry should exhaust");
        assert_eq!(failure.stop_reason(), RetryStopReason::PolicyExhausted);
        assert!(!failure.error().is_exhausted(), "{failure:?}");
        assert!(failure.error().exhausted_cause().is_none(), "{failure:?}");
        assert!(std::ptr::eq(failure.last_failure(), failure.error()));
        assert_eq!(failure.last_failure().status(), Some(&transient_status()));

        let failure = RetryLoop::new(true, never_throttle(), Arc::new(NeverRetry), zero_backoff())
            .run(
                async move |_| permanent(),
                async move |d| tokio::time::sleep(d).await,
            )
            .await
            .expect_err("NeverRetry on permanent error should exhaust");
        assert_eq!(failure.stop_reason(), RetryStopReason::PolicyExhausted);
        assert!(!failure.error().is_exhausted(), "{failure:?}");
        assert!(std::ptr::eq(failure.last_failure(), failure.error()));
        assert_eq!(
            failure.last_failure().status().map(|s| s.code),
            Some(Code::PermissionDenied)
        );

        let failure = RetryLoop::new(
            true,
            never_throttle(),
            Arc::new(crate::retry_policy::AlwaysRetry.with_attempt_limit(1)),
            zero_backoff(),
        )
        .run(
            async move |_| permanent(),
            async move |d| tokio::time::sleep(d).await,
        )
        .await
        .expect_err("AlwaysRetry.with_attempt_limit(1) on permanent error should exhaust");
        assert_eq!(failure.stop_reason(), RetryStopReason::PolicyExhausted);
        assert!(!failure.error().is_exhausted(), "{failure:?}");
        assert!(std::ptr::eq(failure.last_failure(), failure.error()));
        assert_eq!(
            failure.last_failure().status().map(|s| s.code),
            Some(Code::PermissionDenied)
        );

        // 3. Direct RetryResult::Exhausted from LimitedAttemptCount.
        let failure = RetryLoop::new(
            true,
            never_throttle(),
            Arc::new(Aip194Strict.with_attempt_limit(2)),
            zero_backoff(),
        )
        .run(
            async move |_| transient(),
            async move |d| tokio::time::sleep(d).await,
        )
        .await
        .expect_err("LimitedAttemptCount should exhaust");
        assert_eq!(failure.stop_reason(), RetryStopReason::PolicyExhausted);
        assert!(!failure.error().is_exhausted(), "{failure:?}");
        assert!(std::ptr::eq(failure.last_failure(), failure.error()));
        assert_eq!(failure.last_failure().status(), Some(&transient_status()));

        // 4. Direct RetryResult::Exhausted from LimitedElapsedTime::on_error.
        let failure = RetryLoop::new(
            true,
            never_throttle(),
            Arc::new(Aip194Strict.with_time_limit(Duration::from_secs(1))),
            zero_backoff(),
        )
        .run(
            async move |_| {
                tokio::time::sleep(Duration::from_secs(2)).await;
                transient()
            },
            async move |d| tokio::time::sleep(d).await,
        )
        .await
        .expect_err("LimitedElapsedTime::on_error should exhaust");
        assert_eq!(failure.stop_reason(), RetryStopReason::PolicyExhausted);
        assert!(!failure.error().is_exhausted(), "{failure:?}");
        assert!(std::ptr::eq(failure.last_failure(), failure.error()));
        assert_eq!(failure.last_failure().status(), Some(&transient_status()));

        // 5. Direct ThrottleResult::Exhausted without outer Error::exhausted wrapper.
        let mut throttler = MockRetryThrottler::new();
        throttler.expect_on_retry_failure().once().return_const(());
        throttler
            .expect_throttle_retry_attempt()
            .once()
            .return_const(true);
        let mut policy = MockRetryPolicy::new();
        policy.expect_remaining_time().times(2).return_const(None);
        policy
            .expect_on_error()
            .once()
            .returning(|_, e| RetryResult::Continue(e));
        policy
            .expect_on_throttle()
            .once()
            .returning(|_, e| ThrottleResult::Exhausted(e));
        let failure = RetryLoop::new(
            true,
            to_retry_throttler(throttler),
            to_retry_policy(policy),
            zero_backoff(),
        )
        .run(
            async move |_| transient(),
            async move |d| tokio::time::sleep(d).await,
        )
        .await
        .expect_err("direct throttle exhaustion should fail");
        assert_eq!(failure.stop_reason(), RetryStopReason::ThrottleExhausted);
        assert!(!failure.error().is_exhausted(), "{failure:?}");
        assert!(std::ptr::eq(failure.last_failure(), failure.error()));
        assert_eq!(failure.last_failure().status(), Some(&transient_status()));
    }

    #[tokio::test(start_paused = true)]
    async fn nested_gax_wrappers_peel_to_last_failure() {
        use crate::retry_policy::{AlwaysRetry, LimitedElapsedTimeError, RetryPolicyExt};

        // 1. LimitedElapsedTime inside LimitedAttemptCount, throttled past time limit.
        let mut throttler = MockRetryThrottler::new();
        throttler.expect_on_retry_failure().once().return_const(());
        throttler
            .expect_throttle_retry_attempt()
            .once()
            .return_const(true);
        let mut backoff = MockBackoffPolicy::new();
        backoff
            .expect_on_failure()
            .once()
            .return_const(Duration::from_secs(1));
        let policy: Arc<dyn RetryPolicy> = Arc::new(NoRemainingTime(
            AlwaysRetry
                .with_time_limit(Duration::from_secs(1))
                .with_attempt_limit(5),
        ));
        let failure = RetryLoop::new(
            true,
            to_retry_throttler(throttler),
            policy,
            to_backoff_policy(backoff),
        )
        .run(
            async move |_| Err::<String, _>(transient_auth()),
            async move |d| tokio::time::sleep(d).await,
        )
        .await
        .expect_err("nested decorators should exhaust on throttle");
        assert_eq!(failure.stop_reason(), RetryStopReason::ThrottleExhausted);
        assert!(failure.error().is_exhausted(), "{failure:?}");
        assert!(failure.last_failure().is_authentication(), "{failure:?}");
        assert!(
            failure.last_failure().is_transient_and_before_rpc(),
            "{failure:?}"
        );

        // 2. LimitedAttemptCount inside LimitedElapsedTime, throttled past time limit.
        let mut throttler = MockRetryThrottler::new();
        throttler.expect_on_retry_failure().once().return_const(());
        throttler
            .expect_throttle_retry_attempt()
            .once()
            .return_const(true);
        let mut backoff = MockBackoffPolicy::new();
        backoff
            .expect_on_failure()
            .once()
            .return_const(Duration::from_secs(1));
        let policy: Arc<dyn RetryPolicy> = Arc::new(NoRemainingTime(
            AlwaysRetry
                .with_attempt_limit(5)
                .with_time_limit(Duration::from_secs(1)),
        ));
        let failure = RetryLoop::new(
            true,
            to_retry_throttler(throttler),
            policy,
            to_backoff_policy(backoff),
        )
        .run(
            async move |_| Err::<String, _>(transient_auth()),
            async move |d| tokio::time::sleep(d).await,
        )
        .await
        .expect_err("nested decorators should exhaust on throttle");
        assert_eq!(failure.stop_reason(), RetryStopReason::ThrottleExhausted);
        assert!(failure.error().is_exhausted(), "{failure:?}");
        assert!(failure.last_failure().is_authentication(), "{failure:?}");
        assert!(
            failure.last_failure().is_transient_and_before_rpc(),
            "{failure:?}"
        );

        // 3. Scheduler wrapping a GAX-owned exhausted error (LimitedElapsedTimeError).
        let mut throttler = MockRetryThrottler::new();
        throttler.expect_on_retry_failure().once().return_const(());
        let mut policy = MockRetryPolicy::new();
        policy
            .expect_remaining_time()
            .times(2)
            .return_const(Duration::from_millis(100));
        policy.expect_on_error().once().returning(|_, e| {
            RetryResult::Continue(Error::exhausted(LimitedElapsedTimeError::new(
                Duration::from_secs(1),
                e,
            )))
        });
        let mut backoff = MockBackoffPolicy::new();
        backoff
            .expect_on_failure()
            .once()
            .return_const(Duration::from_secs(10));
        let sleep = MockSleep::new();
        let failure = RetryLoop::new(
            true,
            to_retry_throttler(throttler),
            to_retry_policy(policy),
            to_backoff_policy(backoff),
        )
        .run(
            async move |_| Err::<String, _>(transient_auth()),
            async move |d| sleep.sleep(d).await,
        )
        .await
        .expect_err("scheduler wrapping GAX exhausted error should fail");
        assert_eq!(failure.stop_reason(), RetryStopReason::SchedulerExhausted);
        assert!(failure.error().is_exhausted(), "{failure:?}");
        assert!(failure.last_failure().is_authentication(), "{failure:?}");
        assert!(
            failure.last_failure().is_transient_and_before_rpc(),
            "{failure:?}"
        );
    }

    #[tokio::test]
    async fn custom_policy_replacement_does_not_recover_discarded_error() {
        let perm_err = || {
            Error::service(
                Status::default()
                    .set_code(Code::PermissionDenied)
                    .set_message("policy-replaced"),
            )
        };

        // 1. Custom policy replaces transient auth error on `on_error`.
        let mut throttler = MockRetryThrottler::new();
        throttler.expect_on_retry_failure().once().return_const(());
        let mut policy = MockRetryPolicy::new();
        policy.expect_remaining_time().once().return_const(None);
        policy
            .expect_on_error()
            .once()
            .returning(move |_, _discarded| RetryResult::Exhausted(perm_err()));
        let mut backoff = MockBackoffPolicy::new();
        backoff
            .expect_on_failure()
            .once()
            .return_const(Duration::ZERO);
        let sleep = MockSleep::new();

        let failure = RetryLoop::new(
            true,
            to_retry_throttler(throttler),
            to_retry_policy(policy),
            to_backoff_policy(backoff),
        )
        .run(
            async move |_| Err::<String, _>(transient_auth()),
            async move |d| sleep.sleep(d).await,
        )
        .await
        .expect_err("custom policy exhaustion should fail");

        assert_eq!(failure.stop_reason(), RetryStopReason::PolicyExhausted);
        assert!(!failure.error().is_exhausted(), "{failure:?}");
        assert_eq!(
            failure.last_failure().status().map(|s| s.code),
            Some(Code::PermissionDenied)
        );
        assert!(!failure.last_failure().is_authentication());
        assert!(!failure.last_failure().is_transient_and_before_rpc());

        // 2. Custom policy replaces transient auth error on `on_throttle`.
        let mut throttler = MockRetryThrottler::new();
        throttler.expect_on_retry_failure().once().return_const(());
        throttler
            .expect_throttle_retry_attempt()
            .once()
            .return_const(true);
        let mut policy = MockRetryPolicy::new();
        policy.expect_remaining_time().times(2).return_const(None);
        policy
            .expect_on_error()
            .once()
            .returning(|_, e| RetryResult::Continue(e));
        policy
            .expect_on_throttle()
            .once()
            .returning(move |_, _discarded| ThrottleResult::Exhausted(perm_err()));
        let mut backoff = MockBackoffPolicy::new();
        backoff
            .expect_on_failure()
            .once()
            .return_const(Duration::ZERO);
        let mut sleep = MockSleep::new();
        sleep
            .expect_sleep()
            .once()
            .returning(|_| Box::pin(async {}));

        let failure = RetryLoop::new(
            true,
            to_retry_throttler(throttler),
            to_retry_policy(policy),
            to_backoff_policy(backoff),
        )
        .run(
            async move |_| Err::<String, _>(transient_auth()),
            async move |d| sleep.sleep(d).await,
        )
        .await
        .expect_err("custom policy throttle replacement should fail");

        assert_eq!(failure.stop_reason(), RetryStopReason::ThrottleExhausted);
        assert_eq!(
            failure.last_failure().status().map(|s| s.code),
            Some(Code::PermissionDenied)
        );
        assert!(!failure.last_failure().is_authentication());
        assert!(!failure.last_failure().is_transient_and_before_rpc());
    }

    #[tokio::test]
    async fn non_gax_exhausted_wrappers_not_unwrapped_in_retry_loop() {
        // 1. Custom policy returns Error::exhausted("custom string").
        let mut throttler = MockRetryThrottler::new();
        throttler.expect_on_retry_failure().once().return_const(());
        let mut policy = MockRetryPolicy::new();
        policy.expect_remaining_time().once().return_const(None);
        policy
            .expect_on_error()
            .once()
            .returning(|_, _| RetryResult::Exhausted(Error::exhausted("custom string")));
        let mut backoff = MockBackoffPolicy::new();
        backoff
            .expect_on_failure()
            .once()
            .return_const(Duration::ZERO);
        let sleep = MockSleep::new();

        let failure = RetryLoop::new(
            true,
            to_retry_throttler(throttler),
            to_retry_policy(policy),
            to_backoff_policy(backoff),
        )
        .run(
            async move |_| Err::<String, _>(transient_auth()),
            async move |d| sleep.sleep(d).await,
        )
        .await
        .expect_err("custom exhausted string should fail");
        assert_eq!(failure.stop_reason(), RetryStopReason::PolicyExhausted);
        assert!(failure.error().is_exhausted(), "{failure:?}");
        assert!(failure.error().exhausted_cause().is_none(), "{failure:?}");
        assert!(std::ptr::eq(failure.last_failure(), failure.error()));
        assert!(!failure.last_failure().is_authentication());

        // 2. Custom policy wraps transient auth error in user-owned CustomWrapper.
        let mut throttler = MockRetryThrottler::new();
        throttler.expect_on_retry_failure().once().return_const(());
        let mut policy = MockRetryPolicy::new();
        policy.expect_remaining_time().once().return_const(None);
        policy
            .expect_on_error()
            .once()
            .returning(|_, e| RetryResult::Exhausted(Error::exhausted(CustomWrapper(e))));
        let mut backoff = MockBackoffPolicy::new();
        backoff
            .expect_on_failure()
            .once()
            .return_const(Duration::ZERO);
        let sleep = MockSleep::new();

        let failure = RetryLoop::new(
            true,
            to_retry_throttler(throttler),
            to_retry_policy(policy),
            to_backoff_policy(backoff),
        )
        .run(
            async move |_| Err::<String, _>(transient_auth()),
            async move |d| sleep.sleep(d).await,
        )
        .await
        .expect_err("custom wrapper should fail");
        assert_eq!(failure.stop_reason(), RetryStopReason::PolicyExhausted);
        assert!(failure.error().is_exhausted(), "{failure:?}");
        assert!(failure.error().exhausted_cause().is_none(), "{failure:?}");
        assert!(std::ptr::eq(failure.last_failure(), failure.error()));
        assert!(!failure.last_failure().is_authentication());
        assert!(!failure.last_failure().is_transient_and_before_rpc());

        // 3. Same via on_throttle.
        let mut throttler = MockRetryThrottler::new();
        throttler.expect_on_retry_failure().once().return_const(());
        throttler
            .expect_throttle_retry_attempt()
            .once()
            .return_const(true);
        let mut policy = MockRetryPolicy::new();
        policy.expect_remaining_time().times(2).return_const(None);
        policy
            .expect_on_error()
            .once()
            .returning(|_, e| RetryResult::Continue(e));
        policy
            .expect_on_throttle()
            .once()
            .returning(|_, e| ThrottleResult::Exhausted(Error::exhausted(CustomWrapper(e))));
        let mut backoff = MockBackoffPolicy::new();
        backoff
            .expect_on_failure()
            .once()
            .return_const(Duration::ZERO);
        let mut sleep = MockSleep::new();
        sleep
            .expect_sleep()
            .once()
            .returning(|_| Box::pin(async {}));

        let failure = RetryLoop::new(
            true,
            to_retry_throttler(throttler),
            to_retry_policy(policy),
            to_backoff_policy(backoff),
        )
        .run(
            async move |_| Err::<String, _>(transient_auth()),
            async move |d| sleep.sleep(d).await,
        )
        .await
        .expect_err("custom wrapper on throttle should fail");
        assert_eq!(failure.stop_reason(), RetryStopReason::ThrottleExhausted);
        assert!(failure.error().is_exhausted(), "{failure:?}");
        assert!(failure.error().exhausted_cause().is_none(), "{failure:?}");
        assert!(std::ptr::eq(failure.last_failure(), failure.error()));
        assert!(!failure.last_failure().is_authentication());
    }

    #[tokio::test]
    async fn permanent_stop_preserves_exhaustion_boundary() {
        use crate::retry_policy::Aip194Strict;

        let zero_backoff = || {
            let mut b = MockBackoffPolicy::new();
            b.expect_on_failure().returning(|_| Duration::ZERO);
            to_backoff_policy(b)
        };
        let never_throttle = || -> Arc<Mutex<dyn RetryThrottler>> {
            Arc::new(Mutex::new(crate::retry_throttler::NeverThrottle))
        };

        // 1. Inner subsystem already returned `Error::exhausted(transient_auth)` and
        // outer `Aip194Strict` classifies it as `Permanent`.
        let failure = RetryLoop::new(
            true,
            never_throttle(),
            Arc::new(Aip194Strict),
            zero_backoff(),
        )
        .run(
            async move |_| Err::<String, _>(Error::exhausted(transient_auth())),
            async move |_| {},
        )
        .await
        .expect_err("inner exhausted error should stop outer loop permanently");
        assert_eq!(failure.stop_reason(), RetryStopReason::Permanent);
        assert!(failure.error().is_exhausted(), "{failure:?}");
        // `last_failure()` does NOT cross the inner exhaustion boundary on `Permanent`.
        assert!(std::ptr::eq(failure.last_failure(), failure.error()));
        assert!(!failure.last_failure().is_authentication());
        assert!(!failure.last_failure().is_transient_and_before_rpc());
        // Direct `exhausted_cause()` remains available for explicit inspection.
        assert!(
            failure
                .error()
                .exhausted_cause()
                .is_some_and(|e| e.is_authentication()),
            "{failure:?}"
        );

        // 2. Custom policy explicitly returns `RetryResult::Permanent(Error::exhausted(e))`.
        let mut policy = MockRetryPolicy::new();
        policy.expect_remaining_time().once().return_const(None);
        policy
            .expect_on_error()
            .once()
            .returning(|_, e| RetryResult::Permanent(Error::exhausted(e)));
        let failure = RetryLoop::new(
            true,
            never_throttle(),
            to_retry_policy(policy),
            zero_backoff(),
        )
        .run(
            async move |_| Err::<String, _>(transient_auth()),
            async move |_| {},
        )
        .await
        .expect_err("custom permanent wrapping exhausted should fail");
        assert_eq!(failure.stop_reason(), RetryStopReason::Permanent);
        assert!(std::ptr::eq(failure.last_failure(), failure.error()));
        assert!(!failure.last_failure().is_authentication());

        // 3. Custom policy returns `RetryResult::Exhausted(Error::exhausted(e))`:
        // `PolicyExhausted` peels the recognized exhaustion wrapper.
        let mut policy = MockRetryPolicy::new();
        policy.expect_remaining_time().once().return_const(None);
        policy
            .expect_on_error()
            .once()
            .returning(|_, e| RetryResult::Exhausted(Error::exhausted(e)));
        let failure = RetryLoop::new(
            true,
            never_throttle(),
            to_retry_policy(policy),
            zero_backoff(),
        )
        .run(
            async move |_| Err::<String, _>(transient_auth()),
            async move |_| {},
        )
        .await
        .expect_err("custom policy exhausted wrapper should fail");
        assert_eq!(failure.stop_reason(), RetryStopReason::PolicyExhausted);
        assert!(failure.error().is_exhausted(), "{failure:?}");
        assert!(failure.last_failure().is_authentication(), "{failure:?}");
        assert!(
            failure.last_failure().is_transient_and_before_rpc(),
            "{failure:?}"
        );
        assert!(std::ptr::eq(
            failure.last_failure(),
            failure
                .error()
                .exhausted_cause()
                .expect("exhausted_cause should peel")
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn multi_attempt_distinct_errors_and_throttle_replacement() {
        use crate::retry_policy::{AlwaysRetry, RetryPolicyExt};

        // 1. Multi-attempt distinct errors ending in `ThrottleExhausted` (error 2 survives).
        let mut call_seq = mockall::Sequence::new();
        let mut call = MockCall::new();
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| numbered_transient(1));
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| numbered_transient(2));

        let mut throttler_seq = mockall::Sequence::new();
        let mut throttler = MockRetryThrottler::new();
        throttler
            .expect_on_retry_failure()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(());
        throttler
            .expect_throttle_retry_attempt()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(false);
        throttler
            .expect_on_retry_failure()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(());
        throttler
            .expect_throttle_retry_attempt()
            .once()
            .in_sequence(&mut throttler_seq)
            .return_const(true);

        let mut backoff_seq = mockall::Sequence::new();
        let mut backoff = MockBackoffPolicy::new();
        backoff
            .expect_on_failure()
            .once()
            .in_sequence(&mut backoff_seq)
            .return_const(Duration::from_millis(500));
        backoff
            .expect_on_failure()
            .once()
            .in_sequence(&mut backoff_seq)
            .return_const(Duration::from_secs(1));

        let policy: Arc<dyn RetryPolicy> = Arc::new(NoRemainingTime(
            AlwaysRetry.with_time_limit(Duration::from_secs(1)),
        ));
        let failure = RetryLoop::new(
            true,
            to_retry_throttler(throttler),
            policy,
            to_backoff_policy(backoff),
        )
        .run(
            async move |attempt| call.call(attempt.remaining_time()),
            async move |d| tokio::time::sleep(d).await,
        )
        .await
        .expect_err("second attempt throttled past expiry should fail");
        assert_eq!(failure.stop_reason(), RetryStopReason::ThrottleExhausted);
        let detail = failure
            .last_failure()
            .status()
            .and_then(|s| s.details.first())
            .expect("should preserve second attempt status details");
        assert!(
            matches!(detail, StatusDetails::DebugInfo(d) if d.detail == "count=2"),
            "{detail:?}"
        );

        // 2. `on_throttle -> ThrottleResult::Continue(replaced)` followed by `SchedulerExhausted`.
        let mut throttler = MockRetryThrottler::new();
        throttler.expect_on_retry_failure().once().return_const(());
        throttler
            .expect_throttle_retry_attempt()
            .once()
            .return_const(true);
        let mut policy = MockRetryPolicy::new();
        policy
            .expect_remaining_time()
            .times(3)
            .return_const(Duration::from_millis(100));
        policy
            .expect_on_error()
            .once()
            .returning(|_, e| RetryResult::Continue(e));
        policy.expect_on_throttle().once().returning(|_, _| {
            ThrottleResult::Continue(Error::http(
                429,
                http::HeaderMap::new(),
                bytes::Bytes::from_static(b"throttled-replacement"),
            ))
        });
        let mut backoff_seq = mockall::Sequence::new();
        let mut backoff = MockBackoffPolicy::new();
        backoff
            .expect_on_failure()
            .once()
            .in_sequence(&mut backoff_seq)
            .return_const(Duration::ZERO);
        backoff
            .expect_on_failure()
            .once()
            .in_sequence(&mut backoff_seq)
            .return_const(Duration::from_secs(10));

        let failure = RetryLoop::new(
            true,
            to_retry_throttler(throttler),
            to_retry_policy(policy),
            to_backoff_policy(backoff),
        )
        .run(
            async move |_| numbered_transient(1),
            async move |d| tokio::time::sleep(d).await,
        )
        .await
        .expect_err("scheduler exhaustion after throttle replacement should fail");
        assert_eq!(failure.stop_reason(), RetryStopReason::SchedulerExhausted);
        assert_eq!(failure.last_failure().http_status_code(), Some(429));
        assert_eq!(
            failure.last_failure().http_payload(),
            Some(&bytes::Bytes::from_static(b"throttled-replacement"))
        );
    }
}
