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

fn tighten_deadline(
    prior: Option<tokio::time::Instant>,
    now: tokio::time::Instant,
    policy_remaining: Option<Duration>,
) -> Option<tokio::time::Instant> {
    let candidate = policy_remaining.and_then(|d| now.checked_add(d));
    match (prior, candidate) {
        (Some(a), Some(b)) => Some(std::cmp::min(a, b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

/// The shared time budget for a logical attempt, including its preparation.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct RetryAttempt {
    deadline: Option<tokio::time::Instant>,
}

impl RetryAttempt {
    /// The absolute retry deadline. `None` means the policy has no representable limit.
    pub fn deadline(&self) -> Option<std::time::Instant> {
        self.deadline.map(tokio::time::Instant::into_std)
    }

    /// The budget left at the time of this call, not a snapshot from before backoff.
    pub fn remaining_time(&self) -> Option<Duration> {
        self.deadline
            .map(|d| d.saturating_duration_since(tokio::time::Instant::now()))
    }
}

/// Run an operation whose callback expects a relative timeout.
/// Use [`RetryLoop::run`] when preparation and dispatch need the same deadline.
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
            async move |attempt: RetryAttempt| inner(attempt.remaining_time()).await,
            sleep,
        )
        .await
}

/// Schedules attempts for one client operation.
#[derive(Debug)]
#[non_exhaustive]
pub struct RetryLoop {
    idempotent: bool,
    retry_throttler: Arc<Mutex<dyn RetryThrottler>>,
    retry_policy: Arc<dyn RetryPolicy>,
    backoff_policy: Arc<dyn BackoffPolicy>,
}

impl RetryLoop {
    /// Creates a runner with the operation's effective retry policies.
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
        }
    }

    /// Runs `inner` until success, a terminal error or retry exhaustion.
    ///
    /// Each entry into `inner` consumes a logical attempt, even if authentication
    /// fails before dispatch. Waiting for backoff or throttling consumes time but
    /// not attempts. The transport enforces the deadline during each attempt.
    pub async fn run<F, S, Response>(self, mut inner: F, sleep: S) -> Result<Response>
    where
        F: AsyncFnMut(RetryAttempt) -> Result<Response> + Send,
        S: AsyncFn(Duration) -> () + Send,
    {
        let Self {
            idempotent,
            retry_throttler,
            retry_policy,
            backoff_policy,
        } = self;
        let loop_start = tokio::time::Instant::now().into_std();
        let mut attempt = RetryLoopAttempt::Initial;
        let mut deadline: Option<tokio::time::Instant> = None;
        loop {
            let mut attempt_count = attempt.count();
            let state = RetryState::new(idempotent)
                .set_attempt_count(attempt_count)
                .set_start(loop_start);
            // Anchor the budget before consulting policy code. The query itself
            // can take time, so check the clock again before sleeping or retrying.
            let now = tokio::time::Instant::now();
            deadline = tighten_deadline(deadline, now, retry_policy.remaining_time(&state));

            if let RetryLoopAttempt::Retry(attempt_count, delay, prev_error) = attempt {
                if deadline.is_some_and(|d| {
                    d.saturating_duration_since(tokio::time::Instant::now()) <= delay
                }) {
                    return Err(Error::exhausted(prev_error));
                }
                sleep(delay).await;

                if deadline.is_some_and(|d| tokio::time::Instant::now() >= d) {
                    return Err(Error::exhausted(prev_error));
                }

                if retry_throttler
                    .lock()
                    .expect("retry throttler lock is poisoned")
                    .throttle_retry_attempt()
                {
                    // Let the policy handle throttling without entering `inner`.
                    let error = match retry_policy.on_throttle(&state, prev_error) {
                        ThrottleResult::Exhausted(e) => {
                            return Err(e);
                        }
                        ThrottleResult::Continue(e) => e,
                    };
                    let delay = backoff_policy.on_failure(&state);
                    attempt = RetryLoopAttempt::Retry(attempt_count, delay, error);
                    continue;
                }

                let now = tokio::time::Instant::now();
                deadline = tighten_deadline(deadline, now, retry_policy.remaining_time(&state));
                if deadline.is_some_and(|d| tokio::time::Instant::now() >= d) {
                    return Err(Error::exhausted(prev_error));
                }
            }
            attempt_count = attempt_count.saturating_add(1);
            let state = state.set_attempt_count(attempt_count);
            match inner(RetryAttempt { deadline }).await {
                Ok(r) => {
                    retry_throttler
                        .lock()
                        .expect("retry throttler lock is poisoned")
                        .on_success();
                    return Ok(r);
                }
                Err(e) => {
                    let flow = retry_policy.on_error(&state, e);
                    let delay = backoff_policy.on_failure(&state);
                    retry_throttler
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
    #[tokio::test(start_paused = true)]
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
        // backoff policy and the remaining time (queried both before and after
        // each backoff sleep).
        let mut retry_seq = mockall::Sequence::new();
        let mut retry_policy = MockRetryPolicy::new();
        retry_policy
            .expect_remaining_time()
            .once()
            .in_sequence(&mut retry_seq)
            .return_const(Some(Duration::from_secs(3)));
        retry_policy
            .expect_remaining_time()
            .times(2)
            .in_sequence(&mut retry_seq)
            .return_const(Some(Duration::from_secs(2)));
        retry_policy
            .expect_remaining_time()
            .times(2)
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
            .times(2 * ERRORS - 1)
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
            .times(3)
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
            .times(4)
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

    #[tokio::test(start_paused = true)]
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
    struct FixedBackoff(Duration);

    impl BackoffPolicy for FixedBackoff {
        fn on_failure(&self, _state: &RetryState) -> Duration {
            self.0
        }
    }

    #[test_case(0, 1; "limit 0 still permits initial attempt")]
    #[test_case(1, 1; "limit 1 permits initial attempt only")]
    #[test_case(2, 2; "limit 2 permits initial plus one retry")]
    #[tokio::test(start_paused = true)]
    async fn pre_dispatch_failure_consumes_attempt(limit: u32, want_entries: usize) {
        use crate::error::CredentialsError;
        use crate::retry_policy::{Aip194Strict, RetryPolicyExt};
        use crate::retry_throttler::NeverThrottle;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let entries = Arc::new(AtomicUsize::new(0));
        let entries_clone = entries.clone();
        let inner = async move |_remaining| -> Result<String> {
            entries_clone.fetch_add(1, Ordering::SeqCst);
            Err(Error::authentication(CredentialsError::from_msg(
                true,
                "transient auth failure",
            )))
        };

        let err = retry_loop(
            inner,
            async |d| tokio::time::sleep(d).await,
            false,
            Arc::new(Mutex::new(NeverThrottle)),
            Arc::new(Aip194Strict.with_attempt_limit(limit)),
            Arc::new(FixedBackoff(Duration::from_millis(10))),
        )
        .await
        .expect_err("pre-dispatch auth failure should exhaust");

        assert!(err.is_authentication(), "{err:?}");
        assert_eq!(entries.load(Ordering::SeqCst), want_entries);
    }

    #[tokio::test(start_paused = true)]
    async fn throttle_is_not_an_attempt() -> anyhow::Result<()> {
        use crate::retry_policy::{Aip194Strict, RetryPolicyExt};
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct RecordingPolicy {
            inner: Arc<dyn RetryPolicy>,
            events: Arc<Mutex<Vec<(&'static str, u32)>>>,
        }

        impl RetryPolicy for RecordingPolicy {
            fn on_error(&self, state: &RetryState, error: Error) -> RetryResult {
                self.events
                    .lock()
                    .unwrap()
                    .push(("on_error", state.attempt_count));
                self.inner.on_error(state, error)
            }

            fn on_throttle(&self, state: &RetryState, error: Error) -> ThrottleResult {
                self.events
                    .lock()
                    .unwrap()
                    .push(("on_throttle", state.attempt_count));
                self.inner.on_throttle(state, error)
            }

            fn remaining_time(&self, state: &RetryState) -> Option<Duration> {
                self.events
                    .lock()
                    .unwrap()
                    .push(("remaining_time", state.attempt_count));
                self.inner.remaining_time(state)
            }
        }

        let events = Arc::new(Mutex::new(Vec::new()));
        let policy = Arc::new(RecordingPolicy {
            inner: Arc::new(Aip194Strict.with_attempt_limit(2)),
            events: events.clone(),
        });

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

        let entries = Arc::new(AtomicUsize::new(0));
        let entries_clone = entries.clone();
        let inner = async move |_remaining| {
            if entries_clone.fetch_add(1, Ordering::SeqCst) == 0 {
                transient()
            } else {
                success()
            }
        };

        let response = retry_loop(
            inner,
            async |d| tokio::time::sleep(d).await,
            true,
            to_retry_throttler(throttler),
            policy,
            Arc::new(FixedBackoff(Duration::from_millis(10))),
        )
        .await?;

        assert_eq!(response, "success");
        assert_eq!(entries.load(Ordering::SeqCst), 2);
        let recorded = events.lock().unwrap().clone();
        assert_eq!(recorded.first(), Some(&("remaining_time", 0)));
        assert!(
            recorded.contains(&("on_error", 1)),
            "expected first on_error with attempt_count=1: {recorded:?}"
        );
        assert!(
            recorded.contains(&("on_throttle", 1)),
            "expected on_throttle with attempt_count=1: {recorded:?}"
        );
        assert!(
            recorded.iter().all(|(_, count)| *count <= 1),
            "throttling must not increment attempt_count: {recorded:?}"
        );
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn local_wait_reduces_budget() -> anyhow::Result<()> {
        use crate::retry_policy::{Aip194Strict, RetryPolicyExt};
        use crate::retry_throttler::NeverThrottle;

        let observed = Arc::new(Mutex::new(Vec::new()));
        let observed_clone = observed.clone();
        let inner = async move |remaining| {
            let mut guard = observed_clone.lock().unwrap();
            guard.push(remaining);
            if guard.len() == 1 {
                transient()
            } else {
                success()
            }
        };

        let response = retry_loop(
            inner,
            async |d| tokio::time::sleep(d).await,
            true,
            Arc::new(Mutex::new(NeverThrottle)),
            Arc::new(Aip194Strict.with_time_limit(Duration::from_secs(5))),
            Arc::new(FixedBackoff(Duration::from_secs(4))),
        )
        .await?;

        assert_eq!(response, "success");
        assert_eq!(
            *observed.lock().unwrap(),
            vec![Some(Duration::from_secs(5)), Some(Duration::from_secs(1))]
        );
        Ok(())
    }

    #[test_case(Duration::from_secs(5), Duration::from_secs(10); "inner tighter")]
    #[test_case(Duration::from_secs(10), Duration::from_secs(5); "outer tighter")]
    #[tokio::test(start_paused = true)]
    async fn nested_time_limits(
        inner_limit: Duration,
        outer_limit: Duration,
    ) -> anyhow::Result<()> {
        use crate::retry_policy::{Aip194Strict, RetryPolicyExt};
        use crate::retry_throttler::NeverThrottle;

        let observed = Arc::new(Mutex::new(Vec::new()));
        let observed_clone = observed.clone();
        let inner = async move |remaining| {
            let mut guard = observed_clone.lock().unwrap();
            guard.push(remaining);
            if guard.len() == 1 {
                transient()
            } else {
                success()
            }
        };

        let policy = Aip194Strict
            .with_time_limit(inner_limit)
            .with_time_limit(outer_limit);
        let response = retry_loop(
            inner,
            async |d| tokio::time::sleep(d).await,
            true,
            Arc::new(Mutex::new(NeverThrottle)),
            Arc::new(policy),
            Arc::new(FixedBackoff(Duration::from_secs(4))),
        )
        .await?;

        assert_eq!(response, "success");
        assert_eq!(
            *observed.lock().unwrap(),
            vec![Some(Duration::from_secs(5)), Some(Duration::from_secs(1))]
        );
        Ok(())
    }

    #[test_case(None, Duration::from_secs(1); "unbounded policy cannot discard prior deadline")]
    #[test_case(Some(Duration::MAX), Duration::from_secs(1); "overflow cannot discard prior deadline")]
    #[test_case(Some(Duration::from_secs(5)), Duration::from_secs(1); "refreshed limit cannot extend prior deadline")]
    #[test_case(Some(Duration::from_millis(500)), Duration::from_millis(500); "tighter limit after wait wins")]
    #[tokio::test(start_paused = true)]
    async fn changing_policy_budget_after_wait(
        post_wait_limit: Option<Duration>,
        want_second_budget: Duration,
    ) -> anyhow::Result<()> {
        use crate::retry_throttler::NeverThrottle;

        #[derive(Debug)]
        struct DynamicBudgetPolicy {
            initial: Duration,
            after_wait: Option<Duration>,
            wait_threshold: Duration,
        }

        impl RetryPolicy for DynamicBudgetPolicy {
            fn on_error(&self, _state: &RetryState, error: Error) -> RetryResult {
                RetryResult::Continue(error)
            }

            fn remaining_time(&self, state: &RetryState) -> Option<Duration> {
                let elapsed = tokio::time::Instant::now()
                    .into_std()
                    .saturating_duration_since(state.start);
                if elapsed >= self.wait_threshold {
                    self.after_wait
                } else {
                    Some(self.initial)
                }
            }
        }

        let observed = Arc::new(Mutex::new(Vec::new()));
        let observed_clone = observed.clone();
        let inner = async move |remaining| {
            let mut guard = observed_clone.lock().unwrap();
            guard.push(remaining);
            if guard.len() == 1 {
                transient()
            } else {
                success()
            }
        };

        let policy = Arc::new(DynamicBudgetPolicy {
            initial: Duration::from_secs(5),
            after_wait: post_wait_limit,
            wait_threshold: Duration::from_secs(4),
        });

        let response = retry_loop(
            inner,
            async |d| tokio::time::sleep(d).await,
            true,
            Arc::new(Mutex::new(NeverThrottle)),
            policy,
            Arc::new(FixedBackoff(Duration::from_secs(4))),
        )
        .await?;

        assert_eq!(response, "success");
        assert_eq!(
            *observed.lock().unwrap(),
            vec![Some(Duration::from_secs(5)), Some(want_second_budget)]
        );
        Ok(())
    }

    #[test_case(false; "policy leaves no room for backoff")]
    #[test_case(true; "policy consumes remaining time after backoff")]
    #[tokio::test(start_paused = true)]
    async fn policy_query_consumes_budget(after_wait: bool) {
        use crate::retry_policy::RetryPolicyExt;
        use crate::retry_throttler::NeverThrottle;
        use tokio::time::Instant;

        #[derive(Debug)]
        struct SlowPolicy(bool);
        impl RetryPolicy for SlowPolicy {
            fn remaining_time(&self, state: &RetryState) -> Option<Duration> {
                let waited = Instant::now().into_std() > state.start;
                if state.attempt_count == 1 && waited == self.0 {
                    // A synchronous policy may wait for a lock. Only that wait
                    // advances the clock here; backoff runs on virtual time.
                    tokio::time::resume();
                    std::thread::sleep(Duration::from_millis(15));
                    tokio::time::pause();
                }
                None
            }
            fn on_error(&self, _: &RetryState, error: Error) -> RetryResult {
                RetryResult::Continue(error)
            }
        }

        let mut entries = 0;
        let err = retry_loop(
            async |_| {
                entries += 1;
                if entries == 1 { transient() } else { success() }
            },
            async |delay| {
                assert!(after_wait, "the policy query left less time than the delay");
                tokio::time::sleep(delay).await;
            },
            true,
            Arc::new(Mutex::new(NeverThrottle)),
            Arc::new(SlowPolicy(after_wait).with_time_limit(Duration::from_millis(20))),
            Arc::new(FixedBackoff(Duration::from_millis(10))),
        )
        .await
        .expect_err("a retry can no longer start in time");
        assert!(err.is_exhausted(), "{err:?}");
        assert_eq!(entries, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn equality_exhaustion_without_sleep_or_dispatch() {
        use crate::retry_policy::{Aip194Strict, RetryPolicyExt};
        use crate::retry_throttler::NeverThrottle;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let entries = Arc::new(AtomicUsize::new(0));
        let sleeps = Arc::new(AtomicUsize::new(0));
        let entries_clone = entries.clone();
        let sleeps_clone = sleeps.clone();

        let start = tokio::time::Instant::now();
        let err = retry_loop(
            async move |_| {
                entries_clone.fetch_add(1, Ordering::SeqCst);
                transient()
            },
            async move |d| {
                sleeps_clone.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(d).await;
            },
            true,
            Arc::new(Mutex::new(NeverThrottle)),
            Arc::new(Aip194Strict.with_time_limit(Duration::from_secs(5))),
            Arc::new(FixedBackoff(Duration::from_secs(5))),
        )
        .await
        .expect_err("equal remaining and delay should exhaust without sleeping");

        assert!(err.is_exhausted(), "{err:?}");
        let got = err
            .source()
            .and_then(|e| e.downcast_ref::<Error>())
            .and_then(|e| e.status());
        assert_eq!(got, Some(&transient_status()), "{err:?}");
        assert_eq!(entries.load(Ordering::SeqCst), 1);
        assert_eq!(sleeps.load(Ordering::SeqCst), 0);
        assert_eq!(start.elapsed(), Duration::ZERO);
    }

    #[tokio::test(start_paused = true)]
    async fn zero_remaining_zero_delay_exhausts_without_sleep_or_dispatch() {
        use crate::retry_throttler::NeverThrottle;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct ZeroRemainingContinue;

        impl RetryPolicy for ZeroRemainingContinue {
            fn on_error(&self, state: &RetryState, error: Error) -> RetryResult {
                crate::retry_policy::Aip194Strict.on_error(state, error)
            }

            fn remaining_time(&self, _state: &RetryState) -> Option<Duration> {
                Some(Duration::ZERO)
            }
        }

        let entries = Arc::new(AtomicUsize::new(0));
        let sleeps = Arc::new(AtomicUsize::new(0));
        let entries_clone = entries.clone();
        let sleeps_clone = sleeps.clone();

        let start = tokio::time::Instant::now();
        let err = retry_loop(
            async move |_| {
                if entries_clone.fetch_add(1, Ordering::SeqCst) == 0 {
                    transient()
                } else {
                    // Stop loop if buggy implementation dispatches past zero remaining.
                    permanent()
                }
            },
            async move |d| {
                sleeps_clone.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(d).await;
            },
            true,
            Arc::new(Mutex::new(NeverThrottle)),
            Arc::new(ZeroRemainingContinue),
            Arc::new(FixedBackoff(Duration::ZERO)),
        )
        .await
        .expect_err("zero remaining with zero delay should exhaust without sleeping");

        assert!(err.is_exhausted(), "{err:?}");
        let got = err
            .source()
            .and_then(|e| e.downcast_ref::<Error>())
            .and_then(|e| e.status());
        assert_eq!(got, Some(&transient_status()), "{err:?}");
        assert_eq!(entries.load(Ordering::SeqCst), 1);
        assert_eq!(sleeps.load(Ordering::SeqCst), 0);
        assert_eq!(start.elapsed(), Duration::ZERO);
    }

    #[tokio::test(start_paused = true)]
    async fn overscheduled_wakeup_exhausts_without_dispatch() {
        use crate::retry_policy::{Aip194Strict, RetryPolicyExt};
        use crate::retry_throttler::NeverThrottle;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let entries = Arc::new(AtomicUsize::new(0));
        let entries_clone = entries.clone();

        let start = tokio::time::Instant::now();
        let err = retry_loop(
            async move |_| {
                entries_clone.fetch_add(1, Ordering::SeqCst);
                transient()
            },
            async |_| {
                // Simulate an overscheduled sleep waking up past the 5s deadline.
                tokio::time::sleep(Duration::from_secs(6)).await;
            },
            true,
            Arc::new(Mutex::new(NeverThrottle)),
            Arc::new(Aip194Strict.with_time_limit(Duration::from_secs(5))),
            Arc::new(FixedBackoff(Duration::from_secs(4))),
        )
        .await
        .expect_err("late wakeup past deadline should exhaust without 2nd dispatch");

        assert!(err.is_exhausted(), "{err:?}");
        let got = err
            .source()
            .and_then(|e| e.downcast_ref::<Error>())
            .and_then(|e| e.status());
        assert_eq!(got, Some(&transient_status()), "{err:?}");
        assert_eq!(entries.load(Ordering::SeqCst), 1);
        assert_eq!(start.elapsed(), Duration::from_secs(6));
    }

    #[tokio::test(start_paused = true)]
    async fn cancellation_while_sleeping() {
        use crate::retry_policy::{Aip194Strict, RetryPolicyExt};
        use crate::retry_throttler::NeverThrottle;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let entries = Arc::new(AtomicUsize::new(0));
        let entries_clone = entries.clone();
        let (sleeping_tx, sleeping_rx) = tokio::sync::oneshot::channel();
        let sleeping_tx = Arc::new(Mutex::new(Some(sleeping_tx)));

        let handle = tokio::spawn(async move {
            retry_loop(
                async move |_| {
                    entries_clone.fetch_add(1, Ordering::SeqCst);
                    transient()
                },
                async move |d| {
                    if let Some(tx) = sleeping_tx.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    tokio::time::sleep(d).await;
                },
                true,
                Arc::new(Mutex::new(NeverThrottle)),
                Arc::new(Aip194Strict.with_time_limit(Duration::from_secs(10))),
                Arc::new(FixedBackoff(Duration::from_secs(5))),
            )
            .await
        });

        sleeping_rx.await.expect("loop should enter sleep");
        handle.abort();
        let _ = handle.await;

        tokio::time::advance(Duration::from_secs(10)).await;
        tokio::task::yield_now().await;
        assert_eq!(entries.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn max_duration_does_not_overflow() -> anyhow::Result<()> {
        use crate::retry_policy::{Aip194Strict, RetryPolicyExt};
        use crate::retry_throttler::NeverThrottle;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let entries = Arc::new(AtomicUsize::new(0));
        let entries_clone = entries.clone();
        let start = tokio::time::Instant::now();

        let response = retry_loop(
            async move |_| {
                if entries_clone.fetch_add(1, Ordering::SeqCst) == 0 {
                    transient()
                } else {
                    success()
                }
            },
            async |d| tokio::time::sleep(d).await,
            true,
            Arc::new(Mutex::new(NeverThrottle)),
            Arc::new(Aip194Strict.with_time_limit(Duration::MAX)),
            Arc::new(FixedBackoff(Duration::from_secs(1))),
        )
        .await?;

        assert_eq!(response, "success");
        assert_eq!(entries.load(Ordering::SeqCst), 2);
        assert_eq!(start.elapsed(), Duration::from_secs(1));
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn post_sleep_zero_budget_exhausts_without_dispatch() {
        use crate::retry_throttler::NeverThrottle;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct ExpiresDuringWaitPolicy;

        impl RetryPolicy for ExpiresDuringWaitPolicy {
            fn on_error(&self, _state: &RetryState, error: Error) -> RetryResult {
                RetryResult::Continue(error)
            }

            fn remaining_time(&self, state: &RetryState) -> Option<Duration> {
                let elapsed = tokio::time::Instant::now()
                    .into_std()
                    .saturating_duration_since(state.start);
                if elapsed >= Duration::from_secs(2) {
                    Some(Duration::ZERO)
                } else {
                    Some(Duration::from_secs(5))
                }
            }
        }

        let entries = Arc::new(AtomicUsize::new(0));
        let entries_clone = entries.clone();
        let err = retry_loop(
            async move |_| {
                entries_clone.fetch_add(1, Ordering::SeqCst);
                transient()
            },
            async |d| tokio::time::sleep(d).await,
            true,
            Arc::new(Mutex::new(NeverThrottle)),
            Arc::new(ExpiresDuringWaitPolicy),
            Arc::new(FixedBackoff(Duration::from_secs(2))),
        )
        .await
        .expect_err("zero budget returned after sleep must exhaust without dispatch");

        assert!(err.is_exhausted(), "{err:?}");
        assert_eq!(entries.load(Ordering::SeqCst), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn throttle_wait_reduces_budget() -> anyhow::Result<()> {
        use crate::retry_policy::{Aip194Strict, RetryPolicyExt};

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

        let observed = Arc::new(Mutex::new(Vec::new()));
        let observed_clone = observed.clone();
        let response = retry_loop(
            async move |remaining| {
                let mut guard = observed_clone.lock().unwrap();
                guard.push(remaining);
                if guard.len() == 1 {
                    transient()
                } else {
                    success()
                }
            },
            async |d| tokio::time::sleep(d).await,
            true,
            to_retry_throttler(throttler),
            Arc::new(Aip194Strict.with_time_limit(Duration::from_secs(5))),
            Arc::new(FixedBackoff(Duration::from_secs(2))),
        )
        .await?;

        assert_eq!(response, "success");
        assert_eq!(
            *observed.lock().unwrap(),
            vec![Some(Duration::from_secs(5)), Some(Duration::from_secs(1))]
        );
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn attempt_budget_tracks_time_without_moving_the_deadline() -> anyhow::Result<()> {
        use crate::retry_policy::{Aip194Strict, RetryPolicyExt};
        use crate::retry_throttler::NeverThrottle;

        let start = tokio::time::Instant::now();
        let deadline = (start + Duration::from_secs(5)).into_std();
        let mut calls = 0;
        let runner = RetryLoop::new(
            true,
            Arc::new(Mutex::new(NeverThrottle)),
            Arc::new(Aip194Strict.with_time_limit(Duration::from_secs(5))),
            Arc::new(FixedBackoff(Duration::from_secs(4))),
        );
        let response = runner
            .run(
                async |attempt: RetryAttempt| {
                    calls += 1;
                    assert_eq!(attempt.deadline(), Some(deadline));
                    if calls == 1 {
                        assert_eq!(attempt.remaining_time(), Some(Duration::from_secs(5)));
                        return transient();
                    }
                    assert_eq!(attempt.remaining_time(), Some(Duration::from_secs(1)));
                    tokio::time::sleep(Duration::from_millis(300)).await;
                    assert_eq!(attempt.remaining_time(), Some(Duration::from_millis(700)));
                    success()
                },
                async |d| tokio::time::sleep(d).await,
            )
            .await?;
        assert_eq!(response, "success");
        assert_eq!(calls, 2);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn attempt_with_overflowing_deadline_is_unbounded() -> anyhow::Result<()> {
        use crate::retry_policy::{Aip194Strict, RetryPolicyExt};
        use crate::retry_throttler::NeverThrottle;
        let mut calls = 0;
        RetryLoop::new(
            true,
            Arc::new(Mutex::new(NeverThrottle)),
            Arc::new(Aip194Strict.with_time_limit(Duration::MAX)),
            Arc::new(FixedBackoff(Duration::from_secs(1))),
        )
        .run(
            async |attempt: RetryAttempt| {
                calls += 1;
                assert_eq!(attempt.deadline(), None);
                assert_eq!(attempt.remaining_time(), None);
                if calls == 1 { transient() } else { success() }
            },
            async |d| tokio::time::sleep(d).await,
        )
        .await?;
        assert_eq!(calls, 2);
        Ok(())
    }

    #[test]
    fn retry_loop_futures_are_send() {
        use crate::retry_policy::Aip194Strict;
        use crate::retry_throttler::NeverThrottle;

        fn assert_send<F: Future + Send>(_: F) {}

        let state = Arc::new(42_u32);
        let state_a = state.clone();
        assert_send(async move {
            let _ = retry_loop(
                async move |_remaining| {
                    let _ = *state_a;
                    success()
                },
                async move |d| tokio::time::sleep(d).await,
                true,
                Arc::new(Mutex::new(NeverThrottle)),
                Arc::new(Aip194Strict),
                Arc::new(FixedBackoff(Duration::from_millis(1))),
            )
            .await;
        });

        assert_send(async move {
            let _ = RetryLoop::new(
                true,
                Arc::new(Mutex::new(NeverThrottle)),
                Arc::new(Aip194Strict),
                Arc::new(FixedBackoff(Duration::from_millis(1))),
            )
            .run(
                async move |_attempt| {
                    let _ = *state;
                    success()
                },
                async move |d| tokio::time::sleep(d).await,
            )
            .await;
        });
    }
}
