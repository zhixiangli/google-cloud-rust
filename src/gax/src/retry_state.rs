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

//! Defines types to query retry policies.

use std::time::Instant;

/// Not part of the public API, subject to change without notice.
///
/// Classification of an attempt error produced before evaluating a retry policy.
///
/// Protocol-specific retry loops (such as bidirectional streams that receive
/// server-issued routing instructions) classify each error before consulting
/// [`RetryPolicy::on_error`][crate::retry_policy::RetryPolicy::on_error].
#[cfg_attr(not(feature = "_internal-semver"), doc(hidden))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum RetryErrorClass {
    /// An ordinary attempt failure subject to standard retry policy, backoff,
    /// and retry throttling rules.
    #[default]
    Ordinary,
    /// A verified protocol routing instruction indicating the request was
    /// routed before service mutation and is not an overload signal.
    VerifiedRoute,
}

/// The input into a retry policy query.
///
/// On an error, the client library queries the retry policy as to whether it
/// should make a new attempt. The client library provides an instance of this
/// type to the retry policy.
///
/// This struct may gain new fields in future versions of the client libraries.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct RetryState {
    /// If true, the request is idempotent and it is safe to retry.
    ///
    /// Some policies retry non-idempotent operations because they are safe for
    /// a given configuration of the service or client.
    pub idempotent: bool,

    /// The start time for this retry loop.
    pub start: Instant,

    /// The number of times the request has been attempted.
    pub attempt_count: u32,

    error_class: RetryErrorClass,
}

impl RetryState {
    /// Create a new instance.
    pub fn new(idempotent: bool) -> Self {
        Self::default().set_idempotent(idempotent)
    }

    /// Update the idempotency.
    pub fn set_idempotent(mut self, v: bool) -> Self {
        self.idempotent = v;
        self
    }

    /// Update the start time, useful in mocks.
    pub fn set_start<T: Into<Instant>>(mut self, v: T) -> Self {
        self.start = v.into();
        self
    }

    /// Update the attempt count, useful in mocks.
    pub fn set_attempt_count<T: Into<u32>>(mut self, v: T) -> Self {
        self.attempt_count = v.into();
        self
    }

    /// Returns `true` if the current error was classified as a verified
    /// protocol routing instruction rather than an ordinary attempt failure.
    ///
    /// Verified protocol routes occur before service mutation and do not
    /// indicate service overload. Standard policies such as
    /// [`Aip194Strict`][crate::retry_policy::Aip194Strict] allow retrying
    /// verified routes even for non-idempotent requests, while outer decorators
    /// (such as attempt or time limits) and explicit vetoes (such as
    /// [`NeverRetry`][crate::retry_policy::NeverRetry]) still apply.
    ///
    /// This flag is read-only and populated solely by protocol-specific retry
    /// loops inside Google Cloud client libraries.
    ///
    /// # Example
    /// ```
    /// # use google_cloud_gax::retry_state::RetryState;
    /// let state = RetryState::new(false);
    /// assert!(!state.is_verified_route());
    /// ```
    pub fn is_verified_route(&self) -> bool {
        self.error_class == RetryErrorClass::VerifiedRoute
    }

    /// Not part of the public API, subject to change without notice.
    ///
    /// Sets the protocol error classification for this retry state.
    #[cfg_attr(not(feature = "_internal-semver"), doc(hidden))]
    pub fn set_error_class(mut self, v: RetryErrorClass) -> Self {
        self.error_class = v;
        self
    }
}

impl std::default::Default for RetryState {
    fn default() -> Self {
        Self {
            start: Instant::now(),
            idempotent: false,
            attempt_count: 0,
            error_class: RetryErrorClass::Ordinary,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_error_class_is_ordinary() {
        assert_eq!(RetryErrorClass::default(), RetryErrorClass::Ordinary);

        let state = RetryState::default();
        assert!(!state.is_verified_route());

        assert!(!RetryState::new(true).is_verified_route());
        assert!(!RetryState::new(false).is_verified_route());
    }

    #[test]
    fn set_error_class_updates_verified_route_query() {
        let state = RetryState::new(false).set_error_class(RetryErrorClass::VerifiedRoute);
        assert!(state.is_verified_route());

        let state = state.set_error_class(RetryErrorClass::Ordinary);
        assert!(!state.is_verified_route());
    }
}
