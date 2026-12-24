// Copyright 2026 Google LLC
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

//! Verify internal retry loop outcome APIs are usable across crate boundaries
//! without enabling `_internal-semver`.

#[cfg(test)]
mod tests {
    use google_cloud_gax::backoff_policy::BackoffPolicy;
    use google_cloud_gax::error::{CredentialsError, Error};
    use google_cloud_gax::retry_loop_internal::{
        RetryAttempt, RetryFailure, RetryLoop, RetryStopReason, retry_loop,
    };
    use google_cloud_gax::retry_policy::{Aip194Strict, RetryPolicy, RetryPolicyExt};
    use google_cloud_gax::retry_state::RetryState;
    use google_cloud_gax::retry_throttler::NeverThrottle;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    #[derive(Debug)]
    struct FixedBackoff(Duration);

    impl BackoffPolicy for FixedBackoff {
        fn on_failure(&self, _state: &RetryState) -> Duration {
            self.0
        }
    }

    #[test]
    fn retry_failure_constructible_and_stop_reason_non_exhaustive() {
        let inner = Error::authentication(CredentialsError::from_msg(true, "mds-503"));
        let wrapped = Error::exhausted(inner);

        let exhausted = RetryFailure::new(RetryStopReason::SchedulerExhausted, wrapped);
        let label = match exhausted.stop_reason() {
            RetryStopReason::Permanent => "permanent",
            RetryStopReason::PolicyExhausted => "policy",
            RetryStopReason::ThrottleExhausted => "throttle",
            RetryStopReason::SchedulerExhausted => "scheduler",
            _ => "other",
        };
        assert_eq!(label, "scheduler");
        assert!(exhausted.error().is_exhausted());
        assert!(exhausted.last_failure().is_authentication());
        assert!(exhausted.last_failure().is_transient_and_before_rpc());
        let cause = exhausted
            .error()
            .exhausted_cause()
            .expect("scheduler wrapper should peel");
        assert!(std::ptr::eq(cause, exhausted.last_failure()));

        // On `PolicyExhausted`, `last_failure()` peels recognized exhaustion wrappers.
        let policy_exhausted =
            RetryFailure::new(RetryStopReason::PolicyExhausted, exhausted.into_error());
        assert!(policy_exhausted.last_failure().is_authentication());
        assert!(
            policy_exhausted
                .last_failure()
                .is_transient_and_before_rpc()
        );

        // On `Permanent`, `last_failure()` preserves the outer error boundary.
        let permanent =
            RetryFailure::new(RetryStopReason::Permanent, policy_exhausted.into_error());
        assert!(std::ptr::eq(permanent.last_failure(), permanent.error()));
        assert!(!permanent.last_failure().is_authentication());
    }

    #[tokio::test(start_paused = true)]
    async fn external_crate_spawn_send_and_attempt_context() {
        let throttler = Arc::new(Mutex::new(NeverThrottle));
        let policy: Arc<dyn RetryPolicy> =
            Arc::new(Aip194Strict.with_time_limit(Duration::from_millis(100)));
        let backoff: Arc<dyn BackoffPolicy> = Arc::new(FixedBackoff(Duration::from_secs(5)));

        let failure = tokio::spawn({
            let throttler = throttler.clone();
            let policy = policy.clone();
            let backoff = backoff.clone();
            async move {
                RetryLoop::new(true, throttler, policy, backoff)
                    .run(
                        async move |attempt: RetryAttempt| {
                            assert!(attempt.remaining_time().is_some());
                            Err::<String, _>(Error::authentication(CredentialsError::from_msg(
                                true,
                                "transient",
                            )))
                        },
                        async move |d| tokio::time::sleep(d).await,
                    )
                    .await
            }
        })
        .await
        .expect("spawned task must not panic")
        .expect_err("scheduler should exhaust");

        assert_eq!(failure.stop_reason(), RetryStopReason::SchedulerExhausted);
        assert!(failure.error().is_exhausted());
        assert!(failure.last_failure().is_authentication());
        assert!(failure.last_failure().is_transient_and_before_rpc());

        // Legacy `retry_loop` also stays `Send` when spawned externally.
        let err = tokio::spawn(async move {
            retry_loop(
                async move |_remaining| {
                    Err::<String, _>(Error::authentication(CredentialsError::from_msg(
                        true,
                        "transient",
                    )))
                },
                async move |d| tokio::time::sleep(d).await,
                true,
                throttler,
                policy,
                backoff,
            )
            .await
        })
        .await
        .expect("spawned legacy task must not panic")
        .expect_err("legacy loop should exhaust");
        assert!(err.is_exhausted());
        assert!(err.exhausted_cause().is_some_and(|e| e.is_authentication()));
    }
}
