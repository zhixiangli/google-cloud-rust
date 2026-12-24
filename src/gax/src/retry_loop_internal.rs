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

use crate::retry_state::{RetryErrorClass, RetryState};
use crate::throttle_result::ThrottleResult;

use super::Result;
use super::backoff_policy::BackoffPolicy;
use super::error::Error;
use super::retry_policy::RetryPolicy;
use super::retry_result::RetryResult;
use super::retry_throttler::RetryThrottler;
use std::sync::{Arc, Mutex};
use std::time::Duration;

enum RetryLoopAttempt {
    // The first attempt
    Initial,
    // (Attempt count, backoff delay, previous error)
    Retry(u32, Duration, Error),
    // (Attempt count, previous error) for an authorized verified protocol route
    VerifiedRoute(u32, Error),
}

impl RetryLoopAttempt {
    fn count(&self) -> u32 {
        match self {
            RetryLoopAttempt::Initial => 0,
            RetryLoopAttempt::Retry(count, _, _) | RetryLoopAttempt::VerifiedRoute(count, _) => {
                *count
            }
        }
    }
}

fn ordinary_classifier(_: &Error) -> RetryErrorClass {
    RetryErrorClass::Ordinary
}

/// Not part of the public API, subject to change without notice.
///
/// Configures and runs an internal retry loop.
///
/// By default, all errors are classified as [`RetryErrorClass::Ordinary`].
/// Protocol-specific retry loops can attach a classifier via
/// [`RetryLoop::with_classifier`] so verified protocol routing instructions
/// are exposed to [`RetryPolicy::on_error`] via
/// [`RetryState::is_verified_route`] and bypass failure backoff and retry
/// throttling while still honoring retry policies, attempt limits, remaining
/// time, and cancellation.
pub struct RetryLoop<C = fn(&Error) -> RetryErrorClass> {
    idempotent: bool,
    retry_throttler: Arc<Mutex<dyn RetryThrottler>>,
    retry_policy: Arc<dyn RetryPolicy>,
    backoff_policy: Arc<dyn BackoffPolicy>,
    classifier: C,
}

impl<C> std::fmt::Debug for RetryLoop<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RetryLoop")
            .field("idempotent", &self.idempotent)
            .field("retry_throttler", &self.retry_throttler)
            .field("retry_policy", &self.retry_policy)
            .field("backoff_policy", &self.backoff_policy)
            .finish_non_exhaustive()
    }
}

impl RetryLoop {
    /// Creates a new retry loop with the default [`RetryErrorClass::Ordinary`]
    /// classifier.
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
            classifier: ordinary_classifier,
        }
    }
}

impl<C> RetryLoop<C> {
    /// Configures a protocol error classifier invoked before
    /// [`RetryPolicy::on_error`].
    ///
    /// Because [`RetryErrorClass::VerifiedRoute`] bypasses backoff and retry
    /// throttling, classifiers should bound consecutive verified routes (for
    /// example by downgrading to [`RetryErrorClass::Ordinary`] after a
    /// protocol-defined hop limit) when used with time-only or unbounded retry
    /// policies.
    pub fn with_classifier<C2>(self, classifier: C2) -> RetryLoop<C2>
    where
        C2: FnMut(&Error) -> RetryErrorClass + Send,
    {
        RetryLoop {
            idempotent: self.idempotent,
            retry_throttler: self.retry_throttler,
            retry_policy: self.retry_policy,
            backoff_policy: self.backoff_policy,
            classifier,
        }
    }
}

impl<C> RetryLoop<C>
where
    C: FnMut(&Error) -> RetryErrorClass + Send,
{
    /// Runs the retry loop for `inner`, using `sleep` for ordinary retry backoff.
    pub async fn run<F, S, Response>(mut self, mut inner: F, sleep: S) -> Result<Response>
    where
        F: AsyncFnMut(Option<Duration>) -> Result<Response> + Send,
        S: AsyncFn(Duration) -> () + Send,
    {
        let loop_start = tokio::time::Instant::now().into_std();
        let mut attempt = RetryLoopAttempt::Initial;
        loop {
            if matches!(attempt, RetryLoopAttempt::VerifiedRoute(..)) {
                tokio::task::coop::consume_budget().await;
            }
            let mut attempt_count = attempt.count();
            let state = RetryState::new(self.idempotent)
                .set_attempt_count(attempt_count)
                .set_start(loop_start);
            let remaining_time = self.retry_policy.remaining_time(&state);

            match attempt {
                RetryLoopAttempt::Initial => {}
                RetryLoopAttempt::VerifiedRoute(_, prev_error) => {
                    if remaining_time.is_some_and(|remaining| remaining.is_zero()) {
                        return Err(Error::exhausted(prev_error));
                    }
                }
                RetryLoopAttempt::Retry(attempt_count, delay, prev_error) => {
                    if remaining_time.is_some_and(|remaining| remaining < delay) {
                        return Err(Error::exhausted(prev_error));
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
                                return Err(e);
                            }
                            ThrottleResult::Continue(e) => e,
                        };
                        let delay = self.backoff_policy.on_failure(&state);
                        attempt = RetryLoopAttempt::Retry(attempt_count, delay, error);
                        continue;
                    }
                }
            }
            attempt_count = attempt_count.saturating_add(1);
            let state = state.set_attempt_count(attempt_count);
            match inner(remaining_time).await {
                Ok(r) => {
                    self.retry_throttler
                        .lock()
                        .expect("retry throttler lock is poisoned")
                        .on_success();
                    return Ok(r);
                }
                Err(e) => {
                    let error_class = (self.classifier)(&e);
                    let state = state.set_error_class(error_class);
                    let flow = self.retry_policy.on_error(&state, e);
                    if error_class == RetryErrorClass::VerifiedRoute {
                        match flow {
                            RetryResult::Permanent(e) | RetryResult::Exhausted(e) => return Err(e),
                            RetryResult::Continue(e) => {
                                attempt = RetryLoopAttempt::VerifiedRoute(attempt_count, e);
                                continue;
                            }
                        }
                    }
                    let delay = self.backoff_policy.on_failure(&state);
                    self.retry_throttler
                        .lock()
                        .expect("retry throttler lock is poisoned")
                        .on_retry_failure(&flow);
                    match flow {
                        RetryResult::Permanent(e) | RetryResult::Exhausted(e) => return Err(e),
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
    inner: F,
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
        .run(inner, sleep)
        .await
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

    fn aborted_status() -> Status {
        Status::default()
            .set_code(Code::Aborted)
            .set_message("redirected")
    }

    fn aborted() -> Result<String> {
        Err(Error::service(aborted_status()))
    }

    #[derive(Debug)]
    struct CountingBackoff {
        delay: Duration,
        calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl CountingBackoff {
        fn new(delay: Duration) -> (Self, Arc<std::sync::atomic::AtomicUsize>) {
            let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            (
                Self {
                    delay,
                    calls: calls.clone(),
                },
                calls,
            )
        }
    }

    impl BackoffPolicy for CountingBackoff {
        fn on_failure(&self, _state: &RetryState) -> Duration {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.delay
        }
    }

    // Use interior mutability for `throttle_calls` because `throttle_retry_attempt(&self)`
    // takes `&self`.
    #[derive(Debug)]
    struct SharedCountingThrottler<T> {
        inner: T,
        throttle_calls: std::sync::atomic::AtomicUsize,
        failure_calls: usize,
        success_calls: usize,
    }

    impl<T: RetryThrottler> SharedCountingThrottler<T> {
        fn new(inner: T) -> Self {
            Self {
                inner,
                throttle_calls: std::sync::atomic::AtomicUsize::new(0),
                failure_calls: 0,
                success_calls: 0,
            }
        }

        fn throttle_calls(&self) -> usize {
            self.throttle_calls
                .load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    impl<T: RetryThrottler> RetryThrottler for SharedCountingThrottler<T> {
        fn throttle_retry_attempt(&self) -> bool {
            self.throttle_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.throttle_retry_attempt()
        }

        fn on_retry_failure(&mut self, error: &RetryResult) {
            self.failure_calls += 1;
            self.inner.on_retry_failure(error);
        }

        fn on_success(&mut self) {
            self.success_calls += 1;
            self.inner.on_success();
        }
    }

    #[test_case(true)]
    #[test_case(false)]
    #[tokio::test]
    async fn verified_route_never_retry_vetoes(idempotent: bool) -> anyhow::Result<()> {
        use crate::retry_policy::NeverRetry;

        let mut call = MockCall::new();
        call.expect_call().once().returning(|_| aborted());
        let inner = async move |d| call.call(d);

        let throttler = MockRetryThrottler::new();
        let backoff = MockBackoffPolicy::new();
        let sleep = MockSleep::new();
        let sleep_fn = async move |d| sleep.sleep(d).await;

        let response = RetryLoop::new(
            idempotent,
            to_retry_throttler(throttler),
            Arc::new(NeverRetry),
            to_backoff_policy(backoff),
        )
        .with_classifier(|e| {
            if e.status().is_some_and(|s| s.code == Code::Aborted) {
                RetryErrorClass::VerifiedRoute
            } else {
                RetryErrorClass::Ordinary
            }
        })
        .run(inner, sleep_fn)
        .await;

        let err = response.expect_err("NeverRetry must veto verified route");
        assert_eq!(err.status(), Some(&aborted_status()));
        Ok(())
    }

    #[test_case(true)]
    #[test_case(false)]
    #[tokio::test]
    async fn verified_route_attempt_limit_one_vetoes(idempotent: bool) -> anyhow::Result<()> {
        use crate::retry_policy::{Aip194Strict, RetryPolicyExt};

        let mut call = MockCall::new();
        call.expect_call().once().returning(|_| aborted());
        let inner = async move |d| call.call(d);

        let throttler = MockRetryThrottler::new();
        let backoff = MockBackoffPolicy::new();
        let sleep = MockSleep::new();
        let sleep_fn = async move |d| sleep.sleep(d).await;

        let response = RetryLoop::new(
            idempotent,
            to_retry_throttler(throttler),
            Arc::new(Aip194Strict.with_attempt_limit(1)),
            to_backoff_policy(backoff),
        )
        .with_classifier(|_| RetryErrorClass::VerifiedRoute)
        .run(inner, sleep_fn)
        .await;

        let err = response.expect_err("attempt_limit(1) must veto verified route");
        assert_eq!(err.status(), Some(&aborted_status()));
        Ok(())
    }

    #[test_case(false, true)]
    #[test_case(true, true)]
    #[test_case(false, false)]
    #[test_case(true, false)]
    #[tokio::test(start_paused = true)]
    async fn verified_route_decorator_orderings_attempt_limit(
        time_outer: bool,
        idempotent: bool,
    ) -> anyhow::Result<()> {
        use crate::retry_policy::{Aip194Strict, RetryPolicyExt};

        let policy: Arc<dyn RetryPolicy> = if time_outer {
            Arc::new(
                Aip194Strict
                    .with_attempt_limit(2)
                    .with_time_limit(Duration::from_secs(5)),
            )
        } else {
            Arc::new(
                Aip194Strict
                    .with_time_limit(Duration::from_secs(5))
                    .with_attempt_limit(2),
            )
        };

        let mut call = MockCall::new();
        call.expect_call().times(2).returning(|_| aborted());
        let inner = async move |d| call.call(d);

        let throttler = MockRetryThrottler::new();
        let backoff = MockBackoffPolicy::new();
        let sleep = MockSleep::new();
        let sleep_fn = async move |d| sleep.sleep(d).await;

        let response = RetryLoop::new(
            idempotent,
            to_retry_throttler(throttler),
            policy,
            to_backoff_policy(backoff),
        )
        .with_classifier(|_| RetryErrorClass::VerifiedRoute)
        .run(inner, sleep_fn)
        .await;

        let err = response.expect_err("attempt limit 2 must stop after 2 attempts");
        assert_eq!(err.status(), Some(&aborted_status()));
        Ok(())
    }

    #[test_case(false, true)]
    #[test_case(true, true)]
    #[test_case(false, false)]
    #[test_case(true, false)]
    #[tokio::test(start_paused = true)]
    async fn verified_route_decorator_orderings_time_limit(
        time_outer: bool,
        idempotent: bool,
    ) -> anyhow::Result<()> {
        use crate::retry_policy::{Aip194Strict, RetryPolicyExt};

        let policy: Arc<dyn RetryPolicy> = if time_outer {
            Arc::new(
                Aip194Strict
                    .with_attempt_limit(5)
                    .with_time_limit(Duration::from_secs(5)),
            )
        } else {
            Arc::new(
                Aip194Strict
                    .with_time_limit(Duration::from_secs(5))
                    .with_attempt_limit(5),
            )
        };

        let attempts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let attempts_inner = attempts.clone();
        let inner = async move |_d| {
            attempts_inner.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            tokio::time::advance(Duration::from_secs(5)).await;
            aborted()
        };

        let throttler = MockRetryThrottler::new();
        let backoff = MockBackoffPolicy::new();
        let sleep = MockSleep::new();
        let sleep_fn = async move |d| sleep.sleep(d).await;

        let response = RetryLoop::new(
            idempotent,
            to_retry_throttler(throttler),
            policy,
            to_backoff_policy(backoff),
        )
        .with_classifier(|_| RetryErrorClass::VerifiedRoute)
        .run(inner, sleep_fn)
        .await;

        let err = response.expect_err("time limit must stop verified route after expiry");
        assert_eq!(err.status(), Some(&aborted_status()));
        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 1);
        Ok(())
    }

    #[tokio::test]
    async fn routing_does_not_charge_breaker() -> anyhow::Result<()> {
        use crate::retry_policy::{Aip194Strict, AlwaysRetry, RetryPolicyExt};
        use crate::retry_throttler::CircuitBreaker;
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Part 1: VerifiedRoute hops do NOT call backoff, do NOT sleep, do NOT
        // charge a tight CircuitBreaker(1, 0, 1), and call on_success() ONLY
        // once when the routed attempt actually succeeds.
        let throttler = Arc::new(Mutex::new(SharedCountingThrottler::new(
            CircuitBreaker::new(1, 0, 1)?,
        )));
        let (backoff, backoff_calls) = CountingBackoff::new(Duration::from_secs(10));
        let sleep_calls = Arc::new(AtomicUsize::new(0));
        let sleep_calls_inner = sleep_calls.clone();

        let mut call_seq = mockall::Sequence::new();
        let mut call = MockCall::new();
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| aborted());
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| aborted());
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| success());

        let result = RetryLoop::new(
            false, // non-idempotent request: verified route still allowed!
            throttler.clone(),
            Arc::new(Aip194Strict.with_attempt_limit(5)),
            Arc::new(backoff),
        )
        .with_classifier(|e| {
            if e.status().is_some_and(|s| s.code == Code::Aborted) {
                RetryErrorClass::VerifiedRoute
            } else {
                RetryErrorClass::Ordinary
            }
        })
        .run(
            async move |d| call.call(d),
            async move |_| {
                sleep_calls_inner.fetch_add(1, Ordering::SeqCst);
            },
        )
        .await?;
        assert_eq!(result, "success");
        assert_eq!(backoff_calls.load(Ordering::SeqCst), 0);
        assert_eq!(sleep_calls.load(Ordering::SeqCst), 0);
        {
            let guard = throttler.lock().expect("not poisoned");
            assert_eq!(guard.failure_calls, 0);
            assert_eq!(guard.throttle_calls(), 0);
            assert_eq!(guard.success_calls, 1);
            // Shared CircuitBreaker balance was not reduced (still un-tripped).
            assert!(!guard.inner.throttle_retry_attempt());
        }

        // Part 2: VerifiedRoute does NOT forge on_success() when the routed
        // attempt fails permanently, and leaves breaker capacity intact so a
        // subsequent ordinary retry on the shared CircuitBreaker(2, 0, 1)
        // is still allowed.
        let shared_throttler = Arc::new(Mutex::new(SharedCountingThrottler::new(
            CircuitBreaker::new(2, 0, 1)?,
        )));
        let (backoff_a, backoff_calls_a) = CountingBackoff::new(Duration::ZERO);
        let mut call_seq = mockall::Sequence::new();
        let mut call = MockCall::new();
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| aborted());
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| transient());
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| success());

        let sleep_calls_a = Arc::new(AtomicUsize::new(0));
        let sleep_calls_a_inner = sleep_calls_a.clone();
        let result = RetryLoop::new(
            true,
            shared_throttler.clone(),
            Arc::new(Aip194Strict.with_attempt_limit(5)),
            Arc::new(backoff_a),
        )
        .with_classifier(|e| {
            if e.status().is_some_and(|s| s.code == Code::Aborted) {
                RetryErrorClass::VerifiedRoute
            } else {
                RetryErrorClass::Ordinary
            }
        })
        .run(
            async move |d| call.call(d),
            async move |_| {
                sleep_calls_a_inner.fetch_add(1, Ordering::SeqCst);
            },
        )
        .await?;
        assert_eq!(result, "success");
        // Only the ordinary transient error charged backoff/sleep/throttler.
        assert_eq!(backoff_calls_a.load(Ordering::SeqCst), 1);
        assert_eq!(sleep_calls_a.load(Ordering::SeqCst), 1);
        {
            let guard = shared_throttler.lock().expect("not poisoned");
            assert_eq!(guard.failure_calls, 1);
            assert_eq!(guard.throttle_calls(), 1);
            assert_eq!(guard.success_calls, 1);
            // Tokens went 2 -> 1 (transient) -> 2 (success), never tripped.
            assert!(!guard.inner.throttle_retry_attempt());
        }

        // Part 2b: VerifiedRoute followed by permanent error -> 0 on_success().
        let no_forge_throttler = Arc::new(Mutex::new(SharedCountingThrottler::new(
            CircuitBreaker::new(1, 0, 1)?,
        )));
        let mut call_seq = mockall::Sequence::new();
        let mut call = MockCall::new();
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| aborted());
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| permanent());
        let (backoff_nf, backoff_calls_nf) = CountingBackoff::new(Duration::ZERO);
        let err = RetryLoop::new(
            true,
            no_forge_throttler.clone(),
            Arc::new(Aip194Strict.with_attempt_limit(5)),
            Arc::new(backoff_nf),
        )
        .with_classifier(|e| {
            if e.status().is_some_and(|s| s.code == Code::Aborted) {
                RetryErrorClass::VerifiedRoute
            } else {
                RetryErrorClass::Ordinary
            }
        })
        .run(async move |d| call.call(d), async move |_| {})
        .await
        .expect_err("permanent error after redirect must fail");
        assert_eq!(err.status().map(|s| s.code), Some(Code::PermissionDenied));
        // Only the ordinary permanent error called backoff/on_retry_failure;
        // on_success() was NEVER called.
        assert_eq!(backoff_calls_nf.load(Ordering::SeqCst), 1);
        {
            let guard = no_forge_throttler.lock().expect("not poisoned");
            assert_eq!(guard.failure_calls, 1);
            assert_eq!(guard.throttle_calls(), 0);
            assert_eq!(guard.success_calls, 0);
        }

        // Part 3: Contrast — ordinary ABORTED under AlwaysRetry DOES call
        // backoff, DOES sleep, and DOES charge & trip CircuitBreaker(1, 0, 1).
        let ordinary_throttler = Arc::new(Mutex::new(SharedCountingThrottler::new(
            CircuitBreaker::new(1, 0, 1)?,
        )));
        let (backoff_ord, backoff_calls_ord) = CountingBackoff::new(Duration::from_millis(5));
        let sleep_calls_ord = Arc::new(AtomicUsize::new(0));
        let sleep_calls_ord_inner = sleep_calls_ord.clone();

        let mut call = MockCall::new();
        call.expect_call().once().returning(|_| aborted());

        #[derive(Debug)]
        struct StopOnThrottle;
        impl RetryPolicy for StopOnThrottle {
            fn on_error(&self, state: &RetryState, error: Error) -> RetryResult {
                AlwaysRetry.on_error(state, error)
            }

            fn on_throttle(&self, _state: &RetryState, error: Error) -> ThrottleResult {
                ThrottleResult::Exhausted(error)
            }
        }

        let err = RetryLoop::new(
            true,
            ordinary_throttler.clone(),
            Arc::new(StopOnThrottle),
            Arc::new(backoff_ord),
        )
        .with_classifier(|_| RetryErrorClass::Ordinary)
        .run(
            async move |d| call.call(d),
            async move |_| {
                sleep_calls_ord_inner.fetch_add(1, Ordering::SeqCst);
            },
        )
        .await
        .expect_err("ordinary ABORTED should charge and trip CircuitBreaker(1, 0, 1)");
        assert_eq!(err.status(), Some(&aborted_status()));
        assert_eq!(backoff_calls_ord.load(Ordering::SeqCst), 1);
        assert_eq!(sleep_calls_ord.load(Ordering::SeqCst), 1);
        {
            let guard = ordinary_throttler.lock().expect("not poisoned");
            assert_eq!(guard.failure_calls, 1);
            assert_eq!(guard.throttle_calls(), 1);
            assert_eq!(guard.success_calls, 0);
            assert!(guard.inner.throttle_retry_attempt());
        }

        Ok(())
    }

    #[test_case(true)]
    #[test_case(false)]
    #[tokio::test]
    async fn custom_policy_veto_on_verified_route(permanent_veto: bool) -> anyhow::Result<()> {
        let mut call = MockCall::new();
        call.expect_call().once().returning(|_| aborted());
        let inner = async move |d| call.call(d);

        let mut retry_policy = MockRetryPolicy::new();
        retry_policy
            .expect_remaining_time()
            .once()
            .return_const(None);
        retry_policy
            .expect_on_error()
            .once()
            .withf(|state, error| {
                state.is_verified_route()
                    && state.attempt_count == 1
                    && error.status() == Some(&aborted_status())
            })
            .returning(move |_, e| {
                if permanent_veto {
                    RetryResult::Permanent(e)
                } else {
                    RetryResult::Exhausted(e)
                }
            });

        // Expect zero calls to throttler, backoff, and sleep.
        let throttler = MockRetryThrottler::new();
        let backoff = MockBackoffPolicy::new();
        let sleep = MockSleep::new();
        let sleep_fn = async move |d| sleep.sleep(d).await;

        let err = RetryLoop::new(
            false,
            to_retry_throttler(throttler),
            to_retry_policy(retry_policy),
            to_backoff_policy(backoff),
        )
        .with_classifier(|_| RetryErrorClass::VerifiedRoute)
        .run(inner, sleep_fn)
        .await
        .expect_err("custom policy veto must stop immediately");
        assert_eq!(err.status(), Some(&aborted_status()));
        Ok(())
    }

    #[tokio::test]
    async fn custom_policy_continue_on_verified_route_then_succeeds() -> anyhow::Result<()> {
        let mut call_seq = mockall::Sequence::new();
        let mut call = MockCall::new();
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| aborted());
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| success());

        let mut retry_policy = MockRetryPolicy::new();
        retry_policy
            .expect_remaining_time()
            .times(2)
            .return_const(None);
        retry_policy
            .expect_on_error()
            .once()
            .withf(|state, error| {
                state.is_verified_route()
                    && state.attempt_count == 1
                    && error.status() == Some(&aborted_status())
            })
            .returning(|_, e| RetryResult::Continue(e));

        let mut throttler = MockRetryThrottler::new();
        throttler.expect_on_success().once().return_const(());
        let backoff = MockBackoffPolicy::new();
        let sleep = MockSleep::new();

        let response = RetryLoop::new(
            false,
            to_retry_throttler(throttler),
            to_retry_policy(retry_policy),
            to_backoff_policy(backoff),
        )
        .with_classifier(|_| RetryErrorClass::VerifiedRoute)
        .run(
            async move |d| call.call(d),
            async move |d| sleep.sleep(d).await,
        )
        .await?;
        assert_eq!(response, "success");
        Ok(())
    }

    #[tokio::test]
    async fn verified_route_enforces_zero_remaining_time_before_dispatch() -> anyhow::Result<()> {
        let mut seq = mockall::Sequence::new();
        let mut call = MockCall::new();
        let mut retry_policy = MockRetryPolicy::new();
        let throttler = MockRetryThrottler::new();
        let backoff = MockBackoffPolicy::new();
        let sleep = MockSleep::new();

        retry_policy
            .expect_remaining_time()
            .once()
            .in_sequence(&mut seq)
            .return_const(Some(Duration::from_millis(50)));
        call.expect_call()
            .once()
            .in_sequence(&mut seq)
            .returning(|_| aborted());
        retry_policy
            .expect_on_error()
            .once()
            .in_sequence(&mut seq)
            .withf(|state, _| state.is_verified_route())
            .returning(|_, e| RetryResult::Continue(e));
        retry_policy
            .expect_remaining_time()
            .once()
            .in_sequence(&mut seq)
            .return_const(Some(Duration::ZERO));

        let err = RetryLoop::new(
            false,
            to_retry_throttler(throttler),
            to_retry_policy(retry_policy),
            to_backoff_policy(backoff),
        )
        .with_classifier(|_| RetryErrorClass::VerifiedRoute)
        .run(
            async move |d| call.call(d),
            async move |d| sleep.sleep(d).await,
        )
        .await
        .expect_err("zero remaining time must stop before dispatching route hop");
        assert!(err.is_exhausted(), "{err:?}");
        let got = err
            .source()
            .and_then(|e| e.downcast_ref::<Error>())
            .and_then(|e| e.status());
        assert_eq!(got, Some(&aborted_status()), "{err:?}");
        Ok(())
    }

    #[tokio::test]
    async fn verified_route_not_blocked_by_already_tripped_breaker() -> anyhow::Result<()> {
        use crate::retry_policy::{Aip194Strict, RetryPolicyExt};
        use crate::retry_throttler::CircuitBreaker;

        // Already tripped breaker: tokens == min_tokens.
        let throttler = Arc::new(Mutex::new(SharedCountingThrottler::new(
            CircuitBreaker::new(1, 1, 1)?,
        )));
        assert!(throttler.lock().unwrap().inner.throttle_retry_attempt());

        let mut call_seq = mockall::Sequence::new();
        let mut call = MockCall::new();
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| aborted());
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| success());

        let backoff = MockBackoffPolicy::new();
        let sleep = MockSleep::new();
        let result = RetryLoop::new(
            false,
            throttler.clone(),
            Arc::new(Aip194Strict.with_attempt_limit(3)),
            to_backoff_policy(backoff),
        )
        .with_classifier(|_| RetryErrorClass::VerifiedRoute)
        .run(
            async move |d| call.call(d),
            async move |d| sleep.sleep(d).await,
        )
        .await?;
        assert_eq!(result, "success");
        let guard = throttler.lock().expect("not poisoned");
        assert_eq!(guard.throttle_calls(), 0);
        assert_eq!(guard.failure_calls, 0);
        assert_eq!(guard.success_calls, 1);
        Ok(())
    }

    #[tokio::test]
    async fn verified_route_cancellation_stops_loop() -> anyhow::Result<()> {
        use crate::retry_policy::Aip194Strict;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let attempts = Arc::new(AtomicUsize::new(0));
        let entered_second = Arc::new(tokio::sync::Notify::new());
        let attempts_inner = attempts.clone();
        let entered_second_inner = entered_second.clone();

        let throttler = MockRetryThrottler::new();
        let backoff = MockBackoffPolicy::new();
        let sleep = MockSleep::new();

        let fut = RetryLoop::new(
            false,
            to_retry_throttler(throttler),
            Arc::new(Aip194Strict),
            to_backoff_policy(backoff),
        )
        .with_classifier(|_| RetryErrorClass::VerifiedRoute)
        .run(
            async move |_| {
                let n = attempts_inner.fetch_add(1, Ordering::SeqCst) + 1;
                if n == 1 {
                    aborted()
                } else {
                    entered_second_inner.notify_one();
                    std::future::pending::<Result<String>>().await
                }
            },
            async move |d| sleep.sleep(d).await,
        );

        let handle = tokio::spawn(fut);
        tokio::time::timeout(Duration::from_secs(2), entered_second.notified())
            .await
            .expect("second attempt should start after verified route");
        handle.abort();
        let join_err = handle.await.expect_err("task should be cancelled");
        assert!(join_err.is_cancelled());
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        Ok(())
    }

    #[tokio::test]
    async fn default_retry_loop_always_passes_ordinary() -> anyhow::Result<()> {
        let mut call = MockCall::new();
        call.expect_call().once().returning(|_| aborted());

        let mut retry_policy = MockRetryPolicy::new();
        retry_policy
            .expect_remaining_time()
            .once()
            .return_const(None);
        retry_policy
            .expect_on_error()
            .once()
            .withf(|state, error| {
                !state.is_verified_route() && error.status() == Some(&aborted_status())
            })
            .returning(|_, e| RetryResult::Permanent(e));

        let mut throttler = MockRetryThrottler::new();
        throttler.expect_on_retry_failure().once().return_const(());
        let mut backoff = MockBackoffPolicy::new();
        backoff
            .expect_on_failure()
            .once()
            .return_const(Duration::ZERO);
        let sleep = MockSleep::new();

        let err = retry_loop(
            async move |d| call.call(d),
            async move |d| sleep.sleep(d).await,
            true,
            to_retry_throttler(throttler),
            to_retry_policy(retry_policy),
            to_backoff_policy(backoff),
        )
        .await
        .expect_err("ordinary ABORTED should stop");
        assert_eq!(err.status(), Some(&aborted_status()));
        Ok(())
    }

    #[test]
    fn retry_loop_builder_is_send_and_debug() {
        use crate::exponential_backoff::ExponentialBackoff;
        use crate::retry_policy::Aip194Strict;
        use crate::retry_throttler::NeverThrottle;

        fn assert_send<T: Send>(_: &T) {}

        let default_loop = RetryLoop::new(
            false,
            Arc::new(Mutex::new(NeverThrottle)),
            Arc::new(Aip194Strict),
            Arc::new(ExponentialBackoff::default()),
        );
        assert!(format!("{default_loop:?}").contains("RetryLoop"));
        assert_send(&default_loop);

        async fn outer_caller() -> Result<String> {
            let mut seen = 0_usize;
            RetryLoop::new(
                false,
                Arc::new(Mutex::new(NeverThrottle)),
                Arc::new(Aip194Strict),
                Arc::new(ExponentialBackoff::default()),
            )
            .with_classifier(move |e| {
                seen += 1;
                if seen <= 2 && e.status().is_some_and(|s| s.code == Code::Aborted) {
                    RetryErrorClass::VerifiedRoute
                } else {
                    RetryErrorClass::Ordinary
                }
            })
            .run(
                async move |_| Ok("ok".to_string()),
                async move |d| tokio::time::sleep(d).await,
            )
            .await
        }

        let fut = outer_caller();
        assert_send(&fut);
    }

    #[test]
    fn verified_route_ready_loop_respects_cancellation_and_does_not_starve() -> anyhow::Result<()> {
        use crate::retry_policy::{Aip194Strict, RetryPolicyExt};
        use crate::retry_throttler::NeverThrottle;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;

        rt.block_on(async {
            // 1. A ready-returning VerifiedRoute loop exceeding Tokio's coop
            // budget (128) must yield cooperatively so a sibling task runs.
            let sibling_ran = Arc::new(AtomicBool::new(false));
            let sibling_ran_inner = sibling_ran.clone();
            let sibling = tokio::spawn(async move {
                sibling_ran_inner.store(true, Ordering::SeqCst);
            });
            let (backoff, _) = CountingBackoff::new(Duration::ZERO);
            let _ = RetryLoop::new(
                false,
                Arc::new(Mutex::new(NeverThrottle)),
                Arc::new(Aip194Strict.with_attempt_limit(512)),
                Arc::new(backoff),
            )
            .with_classifier(|_| RetryErrorClass::VerifiedRoute)
            .run(
                async move |_| aborted(),
                async move |d| tokio::time::sleep(d).await,
            )
            .await;
            assert!(
                sibling_ran.load(Ordering::SeqCst),
                "ready VerifiedRoute loop must yield cooperatively to sibling tasks"
            );
            sibling.await?;

            // 2. A ready-returning VerifiedRoute loop must yield so an
            // external cancellation signal can preempt it without hanging.
            let attempts = Arc::new(AtomicUsize::new(0));
            let attempts_inner = attempts.clone();
            let (tx, rx) = tokio::sync::oneshot::channel::<()>();
            let notifier = tokio::spawn(async move {
                let _ = tx.send(());
            });
            let (backoff2, _) = CountingBackoff::new(Duration::ZERO);
            let cancelled = tokio::select! {
                biased;
                _ = rx => true,
                _ = RetryLoop::new(
                    false,
                    Arc::new(Mutex::new(NeverThrottle)),
                    Arc::new(Aip194Strict),
                    Arc::new(backoff2),
                )
                .with_classifier(|_| RetryErrorClass::VerifiedRoute)
                .run(
                    async move |_| {
                        if attempts_inner.fetch_add(1, Ordering::SeqCst) >= 1024 {
                            permanent()
                        } else {
                            aborted()
                        }
                    },
                    async move |d| tokio::time::sleep(d).await,
                ) => false,
            };
            notifier.await?;
            assert!(
                cancelled,
                "ready VerifiedRoute loop must yield so cancellation branch wins"
            );
            assert!(
                attempts.load(Ordering::SeqCst) < 1024,
                "expected preemption before safety cap, saw {} attempts",
                attempts.load(Ordering::SeqCst)
            );
            Ok::<(), anyhow::Error>(())
        })
    }

    #[tokio::test(start_paused = true)]
    async fn verified_route_forwards_shrinking_remaining_time_and_exact_attempt_counts()
    -> anyhow::Result<()> {
        use crate::retry_policy::{Aip194Strict, RetryPolicyExt};
        use crate::retry_throttler::NeverThrottle;
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Part 1: Shrinking remaining_time is forwarded to inner(), and a positive
        // sub-backoff remaining_time (1ns < 10s fixed backoff) still dispatches.
        let budgets_seen = Arc::new(Mutex::new(Vec::new()));
        let budgets_inner = budgets_seen.clone();
        let (backoff, backoff_calls) = CountingBackoff::new(Duration::from_secs(10));
        let sleep_calls = Arc::new(AtomicUsize::new(0));
        let sleep_calls_inner = sleep_calls.clone();
        let mut attempt = 0_u32;

        let res = RetryLoop::new(
            false,
            Arc::new(Mutex::new(NeverThrottle)),
            Arc::new(Aip194Strict.with_time_limit(Duration::from_secs(5))),
            Arc::new(backoff),
        )
        .with_classifier(|_| RetryErrorClass::VerifiedRoute)
        .run(
            async move |remaining| {
                attempt += 1;
                budgets_inner.lock().expect("not poisoned").push(remaining);
                match attempt {
                    1 => {
                        tokio::time::advance(Duration::from_secs(2)).await;
                        aborted()
                    }
                    2 => {
                        tokio::time::advance(Duration::from_secs(3) - Duration::from_nanos(1))
                            .await;
                        aborted()
                    }
                    3 => success(),
                    _ => unreachable!(),
                }
            },
            async move |d| {
                sleep_calls_inner.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(d).await;
            },
        )
        .await?;
        assert_eq!(res, "success");
        assert_eq!(
            *budgets_seen.lock().expect("not poisoned"),
            vec![
                Some(Duration::from_secs(5)),
                Some(Duration::from_secs(3)),
                Some(Duration::from_nanos(1)),
            ]
        );
        assert_eq!(backoff_calls.load(Ordering::SeqCst), 0);
        assert_eq!(sleep_calls.load(Ordering::SeqCst), 0);

        // Part 2: Exact attempt_count progression (1, 2, 3) under with_attempt_limit(3).
        #[derive(Debug)]
        struct RecordingStrict {
            on_error_counts: Arc<Mutex<Vec<(u32, bool)>>>,
        }
        impl RetryPolicy for RecordingStrict {
            fn on_error(&self, state: &RetryState, error: Error) -> RetryResult {
                self.on_error_counts
                    .lock()
                    .expect("not poisoned")
                    .push((state.attempt_count, state.is_verified_route()));
                Aip194Strict.on_error(state, error)
            }
        }

        let counts = Arc::new(Mutex::new(Vec::new()));
        let policy = RecordingStrict {
            on_error_counts: counts.clone(),
        }
        .with_attempt_limit(3);
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_inner = calls.clone();
        let (backoff2, backoff2_calls) = CountingBackoff::new(Duration::from_secs(10));

        let err = RetryLoop::new(
            false,
            Arc::new(Mutex::new(NeverThrottle)),
            Arc::new(policy),
            Arc::new(backoff2),
        )
        .with_classifier(|_| RetryErrorClass::VerifiedRoute)
        .run(
            async move |_| {
                calls_inner.fetch_add(1, Ordering::SeqCst);
                aborted()
            },
            async move |_| {},
        )
        .await
        .expect_err("attempt_limit(3) must stop after 3 attempts");
        assert_eq!(err.status(), Some(&aborted_status()));
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert_eq!(
            *counts.lock().expect("not poisoned"),
            vec![(1, true), (2, true), (3, true)]
        );
        assert_eq!(backoff2_calls.load(Ordering::SeqCst), 0);
        Ok(())
    }

    #[tokio::test]
    async fn verified_route_stateful_classifier_downgrades_to_ordinary() -> anyhow::Result<()> {
        use crate::retry_policy::{Aip194Strict, RetryPolicyExt};
        use crate::retry_throttler::CircuitBreaker;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct RecordingStrict {
            seen: Arc<Mutex<Vec<(u32, bool)>>>,
        }
        impl RetryPolicy for RecordingStrict {
            fn on_error(&self, state: &RetryState, error: Error) -> RetryResult {
                self.seen
                    .lock()
                    .expect("not poisoned")
                    .push((state.attempt_count, state.is_verified_route()));
                Aip194Strict.on_error(state, error)
            }
        }

        let seen = Arc::new(Mutex::new(Vec::new()));
        let policy = RecordingStrict { seen: seen.clone() }.with_attempt_limit(10);
        let throttler = Arc::new(Mutex::new(SharedCountingThrottler::new(
            CircuitBreaker::new(10, 5, 1)?,
        )));
        let (backoff, backoff_calls) = CountingBackoff::new(Duration::from_secs(5));
        let classifier_calls = Arc::new(AtomicUsize::new(0));
        let classifier_calls_inner = classifier_calls.clone();
        let mut hops = 0_u32;

        let err = RetryLoop::new(
            false,
            throttler.clone(),
            Arc::new(policy),
            Arc::new(backoff),
        )
        .with_classifier(move |e| {
            classifier_calls_inner.fetch_add(1, Ordering::SeqCst);
            if e.status().is_some_and(|s| s.code == Code::Aborted) && hops < 2 {
                hops += 1;
                RetryErrorClass::VerifiedRoute
            } else {
                RetryErrorClass::Ordinary
            }
        })
        .run(async move |_| aborted(), async move |_| {})
        .await
        .expect_err("downgraded 3rd ABORTED must stop as permanent under Aip194Strict");
        assert_eq!(err.status(), Some(&aborted_status()));
        assert_eq!(classifier_calls.load(Ordering::SeqCst), 3);
        assert_eq!(
            *seen.lock().expect("not poisoned"),
            vec![(1, true), (2, true), (3, false)]
        );
        assert_eq!(backoff_calls.load(Ordering::SeqCst), 1);
        {
            let guard = throttler.lock().expect("not poisoned");
            assert_eq!(guard.failure_calls, 1);
            assert_eq!(guard.throttle_calls(), 0);
            assert_eq!(guard.success_calls, 0);
        }

        // Immediate Ok must never invoke classifier.
        let ok_classifier_calls = Arc::new(AtomicUsize::new(0));
        let ok_classifier_calls_inner = ok_classifier_calls.clone();
        let (backoff_ok, _) = CountingBackoff::new(Duration::ZERO);
        let res = RetryLoop::new(
            false,
            Arc::new(Mutex::new(crate::retry_throttler::NeverThrottle)),
            Arc::new(Aip194Strict),
            Arc::new(backoff_ok),
        )
        .with_classifier(move |_| {
            ok_classifier_calls_inner.fetch_add(1, Ordering::SeqCst);
            RetryErrorClass::VerifiedRoute
        })
        .run(async move |_| success(), async move |_| {})
        .await?;
        assert_eq!(res, "success");
        assert_eq!(ok_classifier_calls.load(Ordering::SeqCst), 0);
        Ok(())
    }

    #[tokio::test]
    async fn verified_route_mixed_retry_and_downgrade_continue() -> anyhow::Result<()> {
        use crate::retry_policy::{Aip194Strict, AlwaysRetry, RetryPolicyExt};
        use crate::retry_throttler::CircuitBreaker;
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Part 1: Ordinary (Retry) -> VerifiedRoute -> Ok: entering Retry first
        // must still transition back to zero-sleep/unthrottled VerifiedRoute.
        let throttler = Arc::new(Mutex::new(SharedCountingThrottler::new(
            CircuitBreaker::new(2, 0, 1)?,
        )));
        let (backoff, backoff_calls) = CountingBackoff::new(Duration::ZERO);
        let sleep_calls = Arc::new(AtomicUsize::new(0));
        let sleep_calls_inner = sleep_calls.clone();
        let mut call_seq = mockall::Sequence::new();
        let mut call = MockCall::new();
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| transient());
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| aborted());
        call.expect_call()
            .once()
            .in_sequence(&mut call_seq)
            .returning(|_| success());

        let res = RetryLoop::new(
            true,
            throttler.clone(),
            Arc::new(Aip194Strict.with_attempt_limit(5)),
            Arc::new(backoff),
        )
        .with_classifier(|e| {
            if e.status().is_some_and(|s| s.code == Code::Aborted) {
                RetryErrorClass::VerifiedRoute
            } else {
                RetryErrorClass::Ordinary
            }
        })
        .run(
            async move |d| call.call(d),
            async move |_| {
                sleep_calls_inner.fetch_add(1, Ordering::SeqCst);
            },
        )
        .await?;
        assert_eq!(res, "success");
        assert_eq!(backoff_calls.load(Ordering::SeqCst), 1);
        assert_eq!(sleep_calls.load(Ordering::SeqCst), 1);
        {
            let guard = throttler.lock().expect("not poisoned");
            assert_eq!(guard.failure_calls, 1);
            assert_eq!(guard.throttle_calls(), 1);
            assert_eq!(guard.success_calls, 1);
        }

        // Part 2: Stateful FnMut classifier downgrades hop 2 to Ordinary under
        // AlwaysRetry, entering ordinary Retry backoff/throttling before Ok.
        let throttler2 = Arc::new(Mutex::new(SharedCountingThrottler::new(
            CircuitBreaker::new(2, 0, 1)?,
        )));
        let (backoff2, backoff2_calls) = CountingBackoff::new(Duration::ZERO);
        let sleep_calls2 = Arc::new(AtomicUsize::new(0));
        let sleep_calls2_inner = sleep_calls2.clone();
        let mut call_seq2 = mockall::Sequence::new();
        let mut call2 = MockCall::new();
        call2
            .expect_call()
            .once()
            .in_sequence(&mut call_seq2)
            .returning(|_| aborted());
        call2
            .expect_call()
            .once()
            .in_sequence(&mut call_seq2)
            .returning(|_| aborted());
        call2
            .expect_call()
            .once()
            .in_sequence(&mut call_seq2)
            .returning(|_| success());

        let mut hops = 0_u32;
        let res2 = RetryLoop::new(
            false,
            throttler2.clone(),
            Arc::new(AlwaysRetry.with_attempt_limit(5)),
            Arc::new(backoff2),
        )
        .with_classifier(move |_| {
            hops += 1;
            if hops == 1 {
                RetryErrorClass::VerifiedRoute
            } else {
                RetryErrorClass::Ordinary
            }
        })
        .run(
            async move |d| call2.call(d),
            async move |_| {
                sleep_calls2_inner.fetch_add(1, Ordering::SeqCst);
            },
        )
        .await?;
        assert_eq!(res2, "success");
        assert_eq!(backoff2_calls.load(Ordering::SeqCst), 1);
        assert_eq!(sleep_calls2.load(Ordering::SeqCst), 1);
        {
            let guard = throttler2.lock().expect("not poisoned");
            assert_eq!(guard.failure_calls, 1);
            assert_eq!(guard.throttle_calls(), 1);
            assert_eq!(guard.success_calls, 1);
        }

        // Part 3: Zero-limit decorator boundaries veto immediately without charging.
        for policy in [
            Arc::new(Aip194Strict.with_attempt_limit(0)) as Arc<dyn RetryPolicy>,
            Arc::new(Aip194Strict.with_time_limit(Duration::ZERO)),
        ] {
            let mut call = MockCall::new();
            call.expect_call().once().returning(|_| aborted());
            let throttler = MockRetryThrottler::new();
            let backoff = MockBackoffPolicy::new();
            let sleep = MockSleep::new();
            let err = RetryLoop::new(
                false,
                to_retry_throttler(throttler),
                policy,
                to_backoff_policy(backoff),
            )
            .with_classifier(|_| RetryErrorClass::VerifiedRoute)
            .run(
                async move |d| call.call(d),
                async move |d| sleep.sleep(d).await,
            )
            .await
            .expect_err("zero limit must veto verified route");
            assert_eq!(err.status(), Some(&aborted_status()));
        }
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
}
