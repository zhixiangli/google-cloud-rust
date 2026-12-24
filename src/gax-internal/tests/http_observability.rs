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

#[cfg(all(test, feature = "_internal-http-client"))]
mod tests {
    use google_cloud_auth::credentials::anonymous::Builder as Anonymous;
    use google_cloud_gax::Result;
    use google_cloud_gax::exponential_backoff::ExponentialBackoffBuilder;
    use google_cloud_gax::options::RequestOptions;
    use google_cloud_gax::options::internal::{PathTemplate, RequestOptionsExt};
    use google_cloud_gax::response::Response;
    use google_cloud_gax::retry_policy::{Aip194Strict, RetryPolicyExt};
    use google_cloud_gax_internal::attempt_info::AttemptInfo;
    use google_cloud_gax_internal::http::{NoBody, ReqwestClient};
    use google_cloud_gax_internal::observability::SCHEMA_URL_VALUE;
    use google_cloud_gax_internal::observability::{
        ClientRequestAttributes, DurationMetric, RequestRecorder,
    };
    use google_cloud_gax_internal::options::{ClientConfig, InstrumentationClientInfo};
    use google_cloud_test_utils::test_layer::{AttributeValue, TestLayer, TestLayerGuard};
    use http::{Method, StatusCode};
    use httptest::matchers::request::{body, headers, method, method_path, path};
    use httptest::{Expectation, Server, all_of, responders::*};
    use opentelemetry_semantic_conventions::trace as otel_trace;
    use pretty_assertions::assert_eq;
    use serde::Deserialize;
    use std::collections::BTreeMap;
    use std::sync::{Arc, LazyLock};
    use std::time::Duration;
    use test_case::test_case;
    use tracing::{Instrument, field};
    use tracing_subscriber::layer::SubscriberExt;

    #[derive(Debug, Deserialize, Default, PartialEq)]
    struct TestResponse {
        hello: String,
    }

    const TEST_SERVICE: &str = "test.service";
    const TEST_VERSION: &str = "1.2.3";
    const TEST_ARTIFACT: &str = "google-cloud-test";
    const TEST_HOST: &str = "test.googleapis.com";
    const TEST_RPC_METHOD: &str = "test.Service/method";
    const TEST_URL_TEMPLATE: &str = "/v42/{parent}:method";
    const TEST_RESOURCE: &str = "//test.googleapis.com/projects/p/locations/l/widgets/w";

    static TEST_INSTRUMENTATION_INFO: LazyLock<InstrumentationClientInfo> = LazyLock::new(|| {
        let mut info = InstrumentationClientInfo::default();
        info.service_name = TEST_SERVICE;
        info.client_version = TEST_VERSION;
        info.client_artifact = TEST_ARTIFACT;
        info.default_host = TEST_HOST;
        info
    });

    async fn create_client(tracing_enabled: bool, endpoint: String) -> ReqwestClient {
        let mut config = ClientConfig::default();
        config.tracing = tracing_enabled;
        config.endpoint = Some(endpoint.clone());
        config.cred = Some(Anonymous::new().build());
        let client = ReqwestClient::new(config, &endpoint).await.unwrap();
        if tracing_enabled {
            client.with_instrumentation(&TEST_INSTRUMENTATION_INFO)
        } else {
            client
        }
    }

    #[track_caller]
    fn http_request_attributes(guard: &TestLayerGuard) -> BTreeMap<String, AttributeValue> {
        let captured = TestLayer::capture(guard);
        let http_spans = captured
            .iter()
            .filter(|s| s.name == "http_request")
            .collect::<Vec<_>>();
        let span = match http_spans[..] {
            [span] => span,
            _ => panic!("should capture one `http_request` span, captured: {captured:?}"),
        };
        BTreeMap::from_iter(span.attributes.clone())
    }

    #[track_caller]
    fn client_request_attributes(guard: &TestLayerGuard) -> BTreeMap<String, AttributeValue> {
        let captured = TestLayer::capture(guard);
        let http_spans = captured
            .iter()
            .filter(|s| s.name == "client_request")
            .collect::<Vec<_>>();
        let span = match http_spans[..] {
            [span] => span,
            _ => panic!("should capture one `client_request` span, captured: {captured:?}"),
        };
        BTreeMap::from_iter(span.attributes.clone())
    }

    #[tokio::test]
    async fn success_with_tracing_on() {
        let server = Server::run();
        let server_addr = server.addr();
        let server_url = format!("http://{}", server_addr);
        server.expect(
            Expectation::matching(method_path("GET", "/test"))
                .respond_with(status_code(200).body("{\"hello\": \"world\"}")),
        );

        let client = create_client(true, server_url.clone()).await;
        let guard = TestLayer::initialize();
        let _response = generated_tracing_stub(&client).await;

        let got = http_request_attributes(&guard);
        let want: BTreeMap<String, AttributeValue> = [
            ("otel.name", format!("GET {TEST_URL_TEMPLATE}").into()),
            ("otel.kind", "Client".into()),
            ("rpc.system.name", "http".into()),
            ("http.request.method", "GET".into()),
            ("url.scheme", "http".into()),
            ("url.template", TEST_URL_TEMPLATE.into()),
            ("url.domain", TEST_HOST.into()),
            ("http.response.status_code", 200_i64.into()),
            ("otel.status_code", "UNSET".into()),
            ("gcp.client.service", TEST_SERVICE.into()),
            ("gcp.client.version", TEST_VERSION.into()),
            ("gcp.client.repo", "googleapis/google-cloud-rust".into()),
            ("gcp.client.artifact", TEST_ARTIFACT.into()),
            ("gcp.resource.destination.id", TEST_RESOURCE.into()),
            ("http.response.body.size", 18_i64.into()), // {"hello": "world"} is 18 bytes
            ("gcp.schema.url", SCHEMA_URL_VALUE.into()),
            ("server.address", server_addr.ip().to_string().into()),
            ("server.port", (server_addr.port() as i64).into()),
            ("url.full", format!("{}/test", server_url).into()),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();

        assert_eq!(got, want);
    }

    #[tokio::test]
    async fn success_with_tracing_off() {
        let server = Server::run();
        server.expect(
            Expectation::matching(all_of![method("GET"), path("/test"),])
                .respond_with(status_code(200).body("{\"hello\": \"world\"}")),
        );

        let client = create_client(false, format!("http://{}", server.addr())).await;
        let guard = TestLayer::initialize();

        let request = client.builder(Method::GET, "/test".to_string());
        let _response: Result<Response<TestResponse>> = client
            .execute(request, None::<NoBody>, RequestOptions::default())
            .await;

        let captured = TestLayer::capture(&guard);
        assert_eq!(captured.len(), 0, "Should capture no spans: {:?}", captured);
    }

    #[test_case(StatusCode::BAD_REQUEST, "400", "the HTTP transport reports a [400] error: error"; "400 Bad Request")]
    #[test_case(StatusCode::UNAUTHORIZED, "401", "the HTTP transport reports a [401] error: error"; "401 Unauthorized")]
    #[test_case(StatusCode::FORBIDDEN, "403", "the HTTP transport reports a [403] error: error"; "403 Forbidden")]
    #[test_case(StatusCode::NOT_FOUND, "404", "the HTTP transport reports a [404] error: error"; "404 Not Found")]
    #[test_case(StatusCode::INTERNAL_SERVER_ERROR, "500", "the HTTP transport reports a [500] error: error"; "500 Internal Server Error")]
    #[test_case(StatusCode::SERVICE_UNAVAILABLE, "503", "the HTTP transport reports a [503] error: error"; "503 Service Unavailable")]
    #[tokio::test]
    async fn error_responses(
        http_status_code: StatusCode,
        expected_error_type: &'static str,
        expected_description: &'static str,
    ) {
        let server = Server::run();
        let server_addr = server.addr();
        let server_url = format!("http://{}", server_addr);
        server.expect(
            Expectation::matching(all_of![method("GET"), path("/error"),])
                .respond_with(status_code(http_status_code.as_u16()).body("error")),
        );

        let client = create_client(true, server_url.clone()).await;
        let guard = TestLayer::initialize();

        let options = RequestOptions::default().insert_extension(PathTemplate("/error"));
        let request = client.builder(Method::GET, "/error".to_string());
        let recorder = RequestRecorder::new(*TEST_INSTRUMENTATION_INFO);
        recorder.on_client_request(ClientRequestAttributes::default().set_url_template("/error"));
        let _response: Result<Response<TestResponse>> = recorder
            .scope(async { client.execute(request, None::<NoBody>, options).await })
            .await;

        let got = http_request_attributes(&guard);
        let want: BTreeMap<String, AttributeValue> = [
            (
                "http.response.status_code",
                (http_status_code.as_u16() as i64).into(),
            ),
            ("error.type", expected_error_type.into()),
            ("otel.status_code", "ERROR".into()),
            ("otel.status_description", expected_description.into()),
            // Boilerplate
            ("otel.name", "GET /error".into()),
            ("otel.kind", "Client".into()),
            ("rpc.system.name", "http".into()),
            ("http.request.method", "GET".into()),
            ("url.scheme", "http".into()),
            ("url.template", "/error".into()),
            ("url.domain", TEST_HOST.into()),
            ("gcp.client.service", TEST_SERVICE.into()),
            ("gcp.client.version", TEST_VERSION.into()),
            ("gcp.client.repo", "googleapis/google-cloud-rust".into()),
            ("gcp.client.artifact", TEST_ARTIFACT.into()),
            ("gcp.schema.url", SCHEMA_URL_VALUE.into()),
            ("server.address", server_addr.ip().to_string().into()),
            ("server.port", (server_addr.port() as i64).into()),
            ("url.full", format!("{}/error", server_url).into()),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        assert_eq!(got, want);
    }

    #[tokio::test]
    async fn post_with_body() {
        let server = Server::run();
        let server_addr = server.addr();
        let server_url = format!("http://{}", server_addr);
        server.expect(
            Expectation::matching(all_of![
                method("POST"),
                path("/test"),
                body("{\"name\":\"test\"}"),
            ])
            .respond_with(status_code(201).body("{\"status\": \"created\"}")),
        );

        let client = create_client(true, server_url.clone()).await;
        let guard = TestLayer::initialize();

        let options = RequestOptions::default().insert_extension(PathTemplate("/test"));
        let request = client.builder(Method::POST, "/test".to_string());
        let body = serde_json::json!({"name": "test"});
        let recorder = RequestRecorder::new(*TEST_INSTRUMENTATION_INFO);
        recorder.on_client_request(ClientRequestAttributes::default().set_url_template("/test"));
        let _response: Result<Response<TestResponse>> = recorder
            .scope(async { client.execute(request, Some(body), options).await })
            .await;

        let got = http_request_attributes(&guard);
        let want: BTreeMap<String, AttributeValue> = [
            ("http.response.status_code", 201_i64.into()),
            ("otel.status_code", "UNSET".into()),
            ("otel.name", "POST /test".into()),
            ("otel.kind", "Client".into()),
            ("rpc.system.name", "http".into()),
            ("http.request.method", "POST".into()),
            ("url.scheme", "http".into()),
            ("url.template", "/test".into()),
            ("url.domain", TEST_HOST.into()),
            ("gcp.client.service", TEST_SERVICE.into()),
            ("gcp.client.version", TEST_VERSION.into()),
            ("gcp.client.repo", "googleapis/google-cloud-rust".into()),
            ("gcp.client.artifact", TEST_ARTIFACT.into()),
            ("gcp.schema.url", SCHEMA_URL_VALUE.into()),
            ("server.address", server_addr.ip().to_string().into()),
            ("server.port", (server_addr.port() as i64).into()),
            ("url.full", format!("{}/test", server_url).into()),
            ("http.response.body.size", 21_i64.into()), // {"status": "created"} is 21 bytes
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        assert_eq!(got, want);
    }

    #[tokio::test]
    async fn error_info_parsing() {
        let server = Server::run();
        let server_addr = server.addr();
        let server_url = format!("http://{}", server_addr);

        let error_body = serde_json::json!({
            "error": {
                "code": 400,
                "message": "Invalid API Key",
                "status": "INVALID_ARGUMENT",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                        "reason": "API_KEY_INVALID",
                        "domain": "googleapis.com",
                        "metadata": {
                            "service": "test.googleapis.com"
                        }
                    }
                ]
            }
        });

        server.expect(
            Expectation::matching(all_of![method("GET"), path("/error-info"),])
                .respond_with(status_code(400).body(error_body.to_string())),
        );

        let client = create_client(true, server_url.clone()).await;
        let guard = TestLayer::initialize();

        let options = RequestOptions::default().insert_extension(PathTemplate("/error-info"));
        let request = client.builder(Method::GET, "/error-info".to_string());
        let recorder = RequestRecorder::new(*TEST_INSTRUMENTATION_INFO);
        recorder
            .on_client_request(ClientRequestAttributes::default().set_url_template("/error-info"));
        let result: Result<Response<TestResponse>> = recorder
            .scope(async { client.execute(request, None::<NoBody>, options).await })
            .await;

        assert!(result.is_err(), "{result:?}");

        let mut got = http_request_attributes(&guard);
        let description = got.remove("otel.status_description");
        let want: BTreeMap<String, AttributeValue> = [
            ("http.response.status_code", 400_i64.into()),
            ("otel.status_code", "ERROR".into()),
            ("error.type", "API_KEY_INVALID".into()),
            ("otel.name", "GET /error-info".into()),
            ("otel.kind", "Client".into()),
            ("rpc.system.name", "http".into()),
            ("http.request.method", "GET".into()),
            ("url.scheme", "http".into()),
            ("url.template", "/error-info".into()),
            ("url.domain", TEST_HOST.into()),
            ("gcp.client.service", TEST_SERVICE.into()),
            ("gcp.client.version", TEST_VERSION.into()),
            ("gcp.client.repo", "googleapis/google-cloud-rust".into()),
            ("gcp.client.artifact", TEST_ARTIFACT.into()),
            ("gcp.schema.url", SCHEMA_URL_VALUE.into()),
            ("server.address", server_addr.ip().to_string().into()),
            ("server.port", (server_addr.port() as i64).into()),
            ("url.full", format!("{}/error-info", server_url).into()),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        assert_eq!(got, want);

        assert!(
            description
                .as_ref()
                .and_then(|d| d.as_string())
                .is_some_and(|d| d.contains("Invalid API Key")),
            "otel.status_description mismatched: {description:?}"
        );
    }

    #[tokio::test]
    async fn test_t3_span_enrichment_hierarchy() {
        let server = Server::run();
        let server_addr = server.addr();
        let server_url = format!("http://{}", server_addr);
        server.expect(
            Expectation::matching(method_path("GET", "/test"))
                .respond_with(status_code(200).body("{\"hello\": \"world\"}")),
        );

        let client = create_client(true, server_url.clone()).await;
        let guard = TestLayer::initialize();
        let result = generated_tracing_stub(&client).await;
        assert!(result.is_ok(), "{result:?}");

        let captured = TestLayer::capture(&guard);
        // We expect t3_span to be captured, and the internal http_request span (T4).
        // t3_span should have the attributes.
        let t3_captured = captured
            .iter()
            .find(|s| s.name == "client_request")
            .unwrap_or_else(|| {
                panic!("cannot find `client_request` span in capture: {captured:#?}")
            });
        assert_eq!(
            t3_captured
                .attributes
                .get(otel_trace::HTTP_RESPONSE_STATUS_CODE),
            Some(&(200_i64).into())
        );
        // Resend count is only set if > 0
        assert!(
            !t3_captured
                .attributes
                .contains_key(otel_trace::HTTP_REQUEST_RESEND_COUNT)
        );

        let t4_captured = captured
            .iter()
            .find(|s| s.name == "http_request")
            .expect("http_request span not found");
        // T4 span should also have the status code (it's set in record_http_response_attributes)
        assert_eq!(
            t4_captured
                .attributes
                .get(otel_trace::HTTP_RESPONSE_STATUS_CODE),
            Some(&(200_i64).into())
        );
    }

    #[tokio::test]
    async fn test_t3_span_enrichment_user_span_with_fields() {
        let server = Server::run();
        let server_addr = server.addr();
        let server_url = format!("http://{}", server_addr);
        server.expect(
            Expectation::matching(all_of![method("GET"), path("/test"),])
                .respond_with(status_code(200).body("{\"hello\": \"world\"}")),
        );

        let client = create_client(true, server_url.clone()).await;
        let guard = TestLayer::initialize();

        let options = RequestOptions::default().insert_extension(PathTemplate("/test"));
        let request = client.builder(Method::GET, "/test".to_string());

        // Create a user span that happens to have the same fields, but NO marker
        let user_span = tracing::info_span!(
            "user_span",
            { { otel_trace::HTTP_RESPONSE_STATUS_CODE } } = field::Empty,
            { { otel_trace::HTTP_REQUEST_RESEND_COUNT } } = field::Empty,
        );

        // Execute the request within the user span
        let _response: Result<Response<TestResponse>> = client
            .execute(request, None::<NoBody>, options)
            .instrument(user_span.clone())
            .await;

        let captured = TestLayer::capture(&guard);
        let user_captured = captured
            .iter()
            .find(|s| s.name == "user_span")
            .expect("user_span not found");

        // Ensure the user span was NOT enriched because it lacked the marker
        assert!(
            !user_captured
                .attributes
                .contains_key(otel_trace::HTTP_RESPONSE_STATUS_CODE)
        );
    }

    // Verify the path starting from execute() records the request and responses.
    //
    // The verification is indirect, we examine the contents of the T3 span and infer the values were
    // recorder.
    #[tokio::test]
    async fn execute_records_request_and_response() {
        let server = Server::run();
        let server_addr = server.addr();
        let server_url = format!("http://{}", server_addr);
        server.expect(
            Expectation::matching(method_path("GET", "/test"))
                .respond_with(status_code(200).body("{\"hello\": \"world\"}")),
        );

        let client = create_client(true, server_url.clone()).await;
        let guard = TestLayer::initialize();

        let _response = generated_tracing_stub(&client).await;

        let got = client_request_attributes(&guard);
        let want: BTreeMap<String, AttributeValue> = [
            (
                "otel.name",
                concat!(env!("CARGO_CRATE_NAME"), "::", "generated_tracing_stub").into(),
            ),
            ("otel.kind", "Internal".into()),
            ("rpc.system.name", "http".into()),
            ("rpc.method", TEST_RPC_METHOD.into()),
            ("gcp.client.service", TEST_SERVICE.into()),
            ("gcp.client.version", TEST_VERSION.into()),
            ("gcp.client.repo", "googleapis/google-cloud-rust".into()),
            ("gcp.client.artifact", TEST_ARTIFACT.into()),
            ("gcp.schema.url", SCHEMA_URL_VALUE.into()),
            ("http.response.status_code", 200_i64.into()),
            ("otel.status_code", "UNSET".into()),
            ("http.request.method", "GET".into()),
            ("server.address", server_addr.ip().to_string().into()),
            ("server.port", (server_addr.port() as i64).into()),
            ("network.peer.address", server_addr.ip().to_string().into()),
            ("network.peer.port", (server_addr.port() as i64).into()),
            ("url.full", format!("{}/test", server_url).into()),
            ("gcp.resource.destination.id", TEST_RESOURCE.into()),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        assert_eq!(got, want);
    }

    // Verify the path starting from `execute_http()` records the request and send errors.
    //
    // The verification is indirect, we examine the contents of the T3 span and infer the values were
    // recorder.
    #[tokio::test]
    async fn execute_records_send_error() -> anyhow::Result<()> {
        // All requests will fail with a send error because there is nothing listening on this endpoint.
        const ENDPOINT: &str = "https://127.0.0.1:1";
        let mut config = ClientConfig::default();
        config.tracing = true;
        config.endpoint = Some(ENDPOINT.to_string());
        config.cred = Some(Anonymous::new().build());
        config.retry_policy = Some(Arc::new(
            Aip194Strict
                .with_time_limit(Duration::from_secs(5))
                .with_attempt_limit(5),
        ));
        config.backoff_policy = Some(Arc::new(
            ExponentialBackoffBuilder::default()
                .with_initial_delay(Duration::from_millis(1))
                .with_maximum_delay(Duration::from_millis(1))
                .build()?,
        ));
        let client = ReqwestClient::new(config, ENDPOINT)
            .await?
            .with_instrumentation(&TEST_INSTRUMENTATION_INFO);
        let guard = TestLayer::initialize();

        let _response = generated_tracing_stub(&client).await;

        let mut got = client_request_attributes(&guard);
        // Must exist, but we do not care about its value.
        assert!(got.remove("otel.status_description").is_some(), "{got:?}");
        assert!(got.remove("error.type").is_some(), "{got:?}");
        assert!(got.remove("http.request.resend_count").is_some(), "{got:?}");

        let want: BTreeMap<String, AttributeValue> = [
            (
                "otel.name",
                concat!(env!("CARGO_CRATE_NAME"), "::", "generated_tracing_stub").into(),
            ),
            ("otel.kind", "Internal".into()),
            ("rpc.system.name", "http".into()),
            ("rpc.method", TEST_RPC_METHOD.into()),
            ("gcp.client.service", TEST_SERVICE.into()),
            ("gcp.client.version", TEST_VERSION.into()),
            ("gcp.client.repo", "googleapis/google-cloud-rust".into()),
            ("gcp.client.artifact", TEST_ARTIFACT.into()),
            ("gcp.schema.url", SCHEMA_URL_VALUE.into()),
            ("server.address", "127.0.0.1".into()),
            ("server.port", (1_i64).into()),
            ("url.full", "https://127.0.0.1:1/test".into()),
            ("http.request.method", "GET".into()),
            ("otel.status_code", "ERROR".into()),
            ("gcp.resource.destination.id", TEST_RESOURCE.into()),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();

        assert_eq!(got, want);
        Ok(())
    }

    // Verify the path starting from `execute_http()` records the request and responses.
    //
    // The verification is indirect, we examine the contents of the T3 span and infer the values were
    // recorder.
    #[tokio::test]
    async fn execute_http_records_request_and_response() {
        let server = Server::run();
        let server_addr = server.addr();
        let server_url = format!("http://{}", server_addr);
        server.expect(
            Expectation::matching(method_path("GET", "/test"))
                .respond_with(status_code(200).body("{\"hello\": \"world\"}")),
        );

        let client = create_client(true, server_url.clone()).await;
        let guard = TestLayer::initialize();

        let _response = execute_http_tracing_stub(&client).await;

        let got = client_request_attributes(&guard);
        let want: BTreeMap<String, AttributeValue> = [
            (
                "otel.name",
                concat!(env!("CARGO_CRATE_NAME"), "::", "execute_http_tracing_stub").into(),
            ),
            ("otel.kind", "Internal".into()),
            ("rpc.system.name", "http".into()),
            ("rpc.method", TEST_RPC_METHOD.into()),
            ("gcp.client.service", TEST_SERVICE.into()),
            ("gcp.client.version", TEST_VERSION.into()),
            ("gcp.client.repo", "googleapis/google-cloud-rust".into()),
            ("gcp.client.artifact", TEST_ARTIFACT.into()),
            ("gcp.schema.url", SCHEMA_URL_VALUE.into()),
            ("http.response.status_code", 200_i64.into()),
            ("server.address", server_addr.ip().to_string().into()),
            ("server.port", (server_addr.port() as i64).into()),
            ("network.peer.address", server_addr.ip().to_string().into()),
            ("network.peer.port", (server_addr.port() as i64).into()),
            ("url.full", format!("{}/test", server_url).into()),
            ("http.request.method", "GET".into()),
            ("otel.status_code", "UNSET".into()),
            ("gcp.resource.destination.id", TEST_RESOURCE.into()),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();

        assert_eq!(got, want);
    }

    // Verify the path starting from `execute_http()` records the request and send errors.
    //
    // The verification is indirect, we examine the contents of the T3 span and infer the values were
    // recorder.
    #[tokio::test]
    async fn execute_http_recorder_send_error() {
        // All requests will fail with a send error because there is nothing listening on this endpoint.
        let client = create_client(true, "https://127.0.0.1:1".to_string()).await;
        let guard = TestLayer::initialize();

        let _response = execute_http_tracing_stub(&client).await;

        let mut got = client_request_attributes(&guard);
        // Must exist, but we do not care about its value.
        assert!(got.remove("otel.status_description").is_some(), "{got:?}");

        let want: BTreeMap<String, AttributeValue> = [
            (
                "otel.name",
                concat!(env!("CARGO_CRATE_NAME"), "::", "execute_http_tracing_stub").into(),
            ),
            ("otel.kind", "Internal".into()),
            ("rpc.system.name", "http".into()),
            ("rpc.method", TEST_RPC_METHOD.into()),
            ("gcp.client.service", TEST_SERVICE.into()),
            ("gcp.client.version", TEST_VERSION.into()),
            ("gcp.client.repo", "googleapis/google-cloud-rust".into()),
            ("gcp.client.artifact", TEST_ARTIFACT.into()),
            ("gcp.schema.url", SCHEMA_URL_VALUE.into()),
            ("server.address", "127.0.0.1".into()),
            ("server.port", (1_i64).into()),
            ("url.full", "https://127.0.0.1:1/test".into()),
            ("http.request.method", "GET".into()),
            ("otel.status_code", "ERROR".into()),
            ("error.type", "CLIENT_CONNECTION_ERROR".into()),
            ("gcp.resource.destination.id", TEST_RESOURCE.into()),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();

        assert_eq!(got, want);
    }

    #[tokio::test]
    async fn generated_propagate_trace_context() {
        let server = Server::run();
        let server_addr = server.addr();
        let server_url = format!("http://{}", server_addr);
        server.expect(
            Expectation::matching(all_of![
                method_path("GET", "/test"),
                headers(httptest::matchers::contains((
                    "traceparent",
                    httptest::matchers::any()
                ))),
            ])
            .respond_with(status_code(200).body("{\"hello\": \"world\"}")),
        );

        let client = create_client(true, server_url.clone()).await;

        let tracer_provider = opentelemetry_sdk::trace::SdkTracerProvider::builder().build();
        let tracer = opentelemetry::trace::TracerProvider::tracer(&tracer_provider, "test");
        let telemetry = tracing_opentelemetry::layer().with_tracer(tracer);
        let subscriber = tracing_subscriber::registry().with(telemetry);
        let _guard = tracing::subscriber::set_default(subscriber);

        let _ = tracing::info_span!("parent_span").entered();
        let result = generated_tracing_stub(&client).await;
        assert!(result.is_ok(), "{result:?}");
    }

    #[tokio::test]
    async fn execute_http_propagate_trace_context() {
        let server = Server::run();
        let server_addr = server.addr();
        let server_url = format!("http://{}", server_addr);
        server.expect(
            Expectation::matching(all_of![
                method_path("GET", "/test"),
                headers(httptest::matchers::contains((
                    "traceparent",
                    httptest::matchers::any()
                ))),
            ])
            .respond_with(status_code(200).body("{\"hello\": \"world\"}")),
        );

        let client = create_client(true, server_url.clone()).await;

        let tracer_provider = opentelemetry_sdk::trace::SdkTracerProvider::builder().build();
        let tracer = opentelemetry::trace::TracerProvider::tracer(&tracer_provider, "test");
        let telemetry = tracing_opentelemetry::layer().with_tracer(tracer);
        let subscriber = tracing_subscriber::registry().with(telemetry);
        let _guard = tracing::subscriber::set_default(subscriber);

        let _ = tracing::info_span!("parent_span").entered();
        let result = execute_http_tracing_stub(&client).await;
        assert!(result.is_ok(), "{result:?}");
    }

    // Simulate a generated client tracing stub.
    async fn generated_tracing_stub(client: &ReqwestClient) -> Result<Response<TestResponse>> {
        let metric = DurationMetric::new(&TEST_INSTRUMENTATION_INFO);
        let (_span, pending) = google_cloud_gax_internal::client_request_signals!(
            metric: metric,
            info: *TEST_INSTRUMENTATION_INFO,
            method: "generated_tracing_stub",
            generated_transport_stub(client));
        pending.await
    }

    // Simulate a generated client transport stub.
    async fn generated_transport_stub(client: &ReqwestClient) -> Result<Response<TestResponse>> {
        let options = RequestOptions::default();
        let request = client.builder(Method::GET, "/test".to_string());
        if let Some(recorder) = RequestRecorder::current() {
            recorder.on_client_request(
                ClientRequestAttributes::default()
                    .set_rpc_method(TEST_RPC_METHOD)
                    .set_url_template(TEST_URL_TEMPLATE)
                    .set_resource_name(TEST_RESOURCE.to_string()),
            );
        }
        client.execute(request, None::<NoBody>, options).await
    }

    // Simulate a hand-crafted client (Storage at this time) using the `execute_http()` path.
    async fn execute_http_transport_stub(client: &ReqwestClient) -> Result<reqwest::Response> {
        let options = RequestOptions::default();
        if let Some(recorder) = RequestRecorder::current() {
            recorder.on_client_request(
                ClientRequestAttributes::default()
                    .set_rpc_method(TEST_RPC_METHOD)
                    .set_url_template(TEST_URL_TEMPLATE)
                    .set_resource_name(TEST_RESOURCE.to_string()),
            );
        }
        let builder = client.http_builder(reqwest::Method::GET, "/test");
        let attempt_info = AttemptInfo::new(0);
        builder.send(options, attempt_info).await
    }

    // Simulate a hand-crafted client (Storage at this time) using the `execute_http()` path.
    async fn execute_http_tracing_stub(client: &ReqwestClient) -> Result<reqwest::Response> {
        let metric = DurationMetric::new(&TEST_INSTRUMENTATION_INFO);
        let (_span, pending) = google_cloud_gax_internal::client_request_signals!(
            metric: metric,
            info: *TEST_INSTRUMENTATION_INFO,
            method: "execute_http_tracing_stub",
            execute_http_transport_stub(client));
        pending.await
    }

    mod deadlines {
        use super::*;
        use google_cloud_auth::credentials::{
            CacheableResource, Credentials, CredentialsProvider, EntityTag,
        };
        use google_cloud_auth::errors::CredentialsError;
        use google_cloud_gax::backoff_policy::BackoffPolicy;
        use google_cloud_gax::retry_state::RetryState;
        use google_cloud_gax::retry_throttler::NeverThrottle;
        use http::{Extensions, HeaderMap};
        use pretty_assertions::assert_eq;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use test_case::test_case;
        use tokio::sync::watch;
        use tokio::time::Instant;

        #[derive(Clone, Debug)]
        struct Timing {
            auth_ms: [u64; 2],
            calls: Arc<AtomicUsize>,
            sleeps: watch::Sender<usize>,
            client_sleeping: Arc<AtomicBool>,
        }

        impl Timing {
            fn set_client_sleeping(&self, active: bool) {
                if self.client_sleeping.swap(active, Ordering::SeqCst) != active {
                    self.sleeps.send_modify(|n| {
                        if active {
                            *n += 1;
                        } else {
                            *n = n.checked_sub(1).expect("active sleep count underflow");
                        }
                    });
                }
            }
        }

        impl CredentialsProvider for Timing {
            async fn headers(
                &self,
                _: Extensions,
            ) -> std::result::Result<CacheableResource<HeaderMap>, CredentialsError> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                let delay = self.auth_ms[n];
                if delay != 0 {
                    tokio::time::sleep(Duration::from_millis(delay)).await;
                }
                // Release the client's simulated sleep slot until backoff runs.
                self.set_client_sleeping(false);
                Ok(CacheableResource::New {
                    data: HeaderMap::new(),
                    entity_tag: EntityTag::default(),
                })
            }
            async fn universe_domain(&self) -> Option<String> {
                None
            }
        }

        impl BackoffPolicy for Timing {
            fn on_failure(&self, _: &RetryState) -> Duration {
                self.set_client_sleeping(true);
                Duration::from_millis(120)
            }
        }

        struct Fixture {
            client: ReqwestClient,
            calls: Arc<AtomicUsize>,
            hits: Arc<AtomicUsize>,
            server: tokio::task::JoinHandle<()>,
        }

        impl Drop for Fixture {
            fn drop(&mut self) {
                self.server.abort();
            }
        }

        impl Fixture {
            async fn new(
                auth_ms: [u64; 2],
                status: StatusCode,
                delay_ms: u64,
            ) -> anyhow::Result<Self> {
                let (sleeps, _) = watch::channel(1);
                let calls = Arc::new(AtomicUsize::new(0));
                let hits = Arc::new(AtomicUsize::new(0));
                let (endpoint, server) = echo_server::start_deadline_server(
                    status,
                    Duration::from_millis(delay_ms),
                    hits.clone(),
                    sleeps.clone(),
                )
                .await?;
                let timing = Timing {
                    auth_ms,
                    calls: calls.clone(),
                    sleeps,
                    client_sleeping: Arc::new(AtomicBool::new(true)),
                };
                let mut config = ClientConfig::default();
                config.tracing = true;
                config.cred = Some(Credentials::from(timing.clone()));
                config.backoff_policy = Some(Arc::new(timing));
                let client = ReqwestClient::new(config, &endpoint)
                    .await?
                    .with_instrumentation(&TEST_INSTRUMENTATION_INFO);
                Ok(Self {
                    client,
                    calls,
                    hits,
                    server,
                })
            }

            async fn execute(&self, mut options: RequestOptions) -> Result<Response<TestResponse>> {
                options.set_idempotency(true);
                options.set_retry_throttler(NeverThrottle);
                let request = self.client.builder(Method::GET, "/test".into());
                let metric = DurationMetric::new(&TEST_INSTRUMENTATION_INFO);
                let (_span, pending) = google_cloud_gax_internal::client_request_signals!(
                    metric: metric, info: *TEST_INSTRUMENTATION_INFO, method: "test",
                    self.client.execute(request,None::<NoBody>,options));
                pending.await
            }
        }

        #[test_case(true; "attempt_timeout")]
        #[test_case(false; "retry time limit")]
        #[tokio::test(start_paused = true)]
        async fn auth_time_reduces_remaining_http_timeout(per_attempt: bool) -> anyhow::Result<()> {
            let fix = Fixture::new([200, 0], StatusCode::OK, 250).await?;
            let budget = Duration::from_millis(350);
            let mut options = RequestOptions::default();
            if per_attempt {
                options.set_attempt_timeout(budget);
            } else {
                options.set_retry_policy(Aip194Strict.with_time_limit(budget));
            }
            let start = Instant::now();
            let err = fix.execute(options).await.unwrap_err();
            assert!(err.is_timeout(), "{err:?}");
            assert_eq!(start.elapsed(), budget);
            assert_eq!(fix.hits.load(Ordering::SeqCst), 1);
            Ok(())
        }

        #[tokio::test(start_paused = true)]
        async fn retry_auth_timeout_after_backoff_clears_prior_response() -> anyhow::Result<()> {
            // 180ms fits a fresh budget, but not the 130ms left after backoff.
            let fix = Fixture::new([0, 180], StatusCode::SERVICE_UNAVAILABLE, 0).await?;
            let guard = TestLayer::initialize();
            let mut options = RequestOptions::default();
            let budget = Duration::from_millis(250);
            options.set_retry_policy(Aip194Strict.with_time_limit(budget));
            let start = Instant::now();
            let err = fix.execute(options).await.unwrap_err();
            assert!(err.is_timeout(), "{err:?}");
            assert_eq!(start.elapsed(), budget);
            assert_eq!(fix.calls.load(Ordering::SeqCst), 2);
            assert_eq!(fix.hits.load(Ordering::SeqCst), 1);
            let spans = TestLayer::capture(&guard);
            let [client, wire] = spans.as_slice() else {
                panic!("{spans:?}")
            };
            assert_eq!(wire.name, "http_request");
            assert_eq!(
                wire.attributes.get("http.response.status_code"),
                Some(&503_i64.into())
            );
            assert_eq!(client.name, "client_request");
            let got = &client.attributes;
            assert_eq!(got.get("error.type"), Some(&"CLIENT_TIMEOUT".into()));
            assert_eq!(got.get("otel.status_code"), Some(&"ERROR".into()));
            for key in [
                "http.response.status_code",
                "network.peer.address",
                "network.peer.port",
                "http.request.resend_count",
            ] {
                assert!(!got.contains_key(key), "{key}: {got:?}");
            }
            Ok(())
        }

        #[test_case([180,0], StatusCode::OK, 1; "auth timeout is not a resend")]
        #[test_case([0,0], StatusCode::SERVICE_UNAVAILABLE, 2; "503 causes a resend")]
        #[tokio::test(start_paused = true)]
        async fn counts_only_dispatched_requests(
            auth_ms: [u64; 2],
            status: StatusCode,
            sent: usize,
        ) -> anyhow::Result<()> {
            let fix = Fixture::new(auth_ms, status, 0).await?;
            let guard = TestLayer::initialize();
            let mut options = RequestOptions::default();
            options.set_attempt_timeout(Duration::from_millis(100));
            options.set_retry_policy(
                Aip194Strict
                    .continue_on_client_timeout()
                    .with_attempt_limit(2),
            );
            assert_eq!(fix.execute(options).await?.into_body().hello, "world");
            assert_eq!(fix.calls.load(Ordering::SeqCst), 2);
            assert_eq!(fix.hits.load(Ordering::SeqCst), sent);
            let spans = TestLayer::capture(&guard);
            assert_eq!(spans.len(), sent + 1);
            let key = "http.request.resend_count";
            assert_eq!(
                spans[0].attributes.get(key).cloned(),
                (sent == 2).then(|| 1_i64.into())
            );
            for (idx, span) in spans[1..].iter().enumerate() {
                assert_eq!(span.name, "http_request");
                assert_eq!(
                    span.attributes.get(key).cloned(),
                    (idx > 0).then(|| (idx as i64).into())
                );
            }
            Ok(())
        }

        // A synchronous tracing subscriber can consume the entire time left
        // between preparing a request and handing it to the HTTP client.
        struct SlowSubscriber {
            target_span: usize,
            seen: AtomicUsize,
        }

        impl SlowSubscriber {
            fn on_span(target_span: usize) -> Self {
                Self {
                    target_span,
                    seen: AtomicUsize::new(0),
                }
            }
        }

        impl tracing_subscriber::Layer<tracing_subscriber::Registry> for SlowSubscriber {
            fn on_new_span(
                &self,
                attrs: &tracing::span::Attributes<'_>,
                _: &tracing::span::Id,
                _: tracing_subscriber::layer::Context<'_, tracing_subscriber::Registry>,
            ) {
                if attrs.metadata().name() == "http_request"
                    && self.seen.fetch_add(1, Ordering::SeqCst) == self.target_span
                {
                    // Only this synchronous callback consumes time. No assertion
                    // depends on how fast the executor or socket runs under load.
                    tokio::time::resume();
                    std::thread::sleep(Duration::from_millis(20));
                    tokio::time::pause();
                }
            }
        }

        #[test_case("attempt")]
        #[test_case("retry")]
        #[test_case("send")]
        #[test_case("send-retry")]
        #[tokio::test(start_paused = true)]
        async fn expired_during_tracing_does_not_dispatch(kind: &str) {
            let server = Server::run();
            server.expect(
                Expectation::matching(method_path("GET", "/test"))
                    .times(0)
                    .respond_with(status_code(200).body("{}")),
            );
            let client = create_client(true, server.url_str("/")).await;
            let guard = TestLayer::initialize_with_filter(SlowSubscriber::on_span(0));
            let limit = Duration::from_millis(10);
            let recorder = RequestRecorder::new(*TEST_INSTRUMENTATION_INFO);
            let mut options = RequestOptions::default();
            let result = recorder
                .clone()
                .scope(async {
                    if kind == "send" || kind == "send-retry" {
                        let attempt = if kind == "send-retry" { 1 } else { 0 };
                        client
                            .http_builder(Method::GET, "/test")
                            .send(options, AttemptInfo::new(attempt).set_remaining_time(limit))
                            .await
                            .map(|_| ())
                    } else {
                        if kind == "attempt" {
                            options.set_attempt_timeout(limit);
                        } else {
                            options.set_retry_policy(Aip194Strict.with_time_limit(limit));
                        }
                        let request = client.builder(Method::GET, "/test".into());
                        client
                            .execute::<NoBody, TestResponse>(request, None, options)
                            .await
                            .map(|_| ())
                    }
                })
                .await;
            let err = result.unwrap_err();
            assert_eq!(recorder.client_snapshot().transport_duration(), None);
            assert!(err.is_timeout(), "{err:?}");
            let attrs = http_request_attributes(&guard);
            assert_eq!(attrs.get("error.type"), Some(&"CLIENT_TIMEOUT".into()));
            assert!(
                !attrs.contains_key("http.request.resend_count"),
                "{attrs:?}"
            );
        }

        #[tokio::test(start_paused = true)]
        async fn retry_expired_during_tracing_clears_prior_response_and_omits_resend()
        -> anyhow::Result<()> {
            let fix = Fixture::new([0, 0], StatusCode::SERVICE_UNAVAILABLE, 0).await?;
            let guard = TestLayer::initialize_with_filter(SlowSubscriber::on_span(1));
            let mut options = RequestOptions::default();
            options.set_attempt_timeout(Duration::from_millis(10));
            options.set_retry_policy(Aip194Strict.with_attempt_limit(3));
            let err = fix.execute(options).await.unwrap_err();
            assert!(err.is_timeout(), "{err:?}");
            assert_eq!(fix.calls.load(Ordering::SeqCst), 2);
            assert_eq!(fix.hits.load(Ordering::SeqCst), 1);

            let spans = TestLayer::capture(&guard);
            let [client, first, second] = spans.as_slice() else {
                panic!("{spans:?}")
            };
            assert_eq!(first.name, "http_request");
            assert_eq!(
                first.attributes.get("http.response.status_code"),
                Some(&503_i64.into())
            );
            assert_eq!(second.name, "http_request");
            assert_eq!(
                second.attributes.get("error.type"),
                Some(&"CLIENT_TIMEOUT".into())
            );
            assert_eq!(
                second.attributes.get("otel.status_code"),
                Some(&"ERROR".into())
            );
            assert!(
                !second.attributes.contains_key("http.request.resend_count"),
                "{second:?}"
            );
            assert_eq!(client.name, "client_request");
            assert_eq!(
                client.attributes.get("error.type"),
                Some(&"CLIENT_TIMEOUT".into())
            );
            for key in [
                "http.response.status_code",
                "network.peer.address",
                "network.peer.port",
                "http.request.resend_count",
            ] {
                assert!(!client.attributes.contains_key(key), "{key}: {client:?}");
            }
            Ok(())
        }
    }
}
