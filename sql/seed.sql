-- Seed data for HTTP Status Codes & Incident Logs

PRAGMA foreign_keys = ON;

INSERT INTO status_codes (code, reason_phrase, category, rfc_ref, retryable, description) VALUES
(200, 'OK', '2xx', 'RFC 9110', 0, 'Standard successful HTTP response.'),
(301, 'Moved Permanently', '3xx', 'RFC 9110', 0, 'Permanent redirect that may change request method on some clients.'),
(308, 'Permanent Redirect', '3xx', 'RFC 7538', 0, 'Permanent redirect that strictly preserves the HTTP method and body.'),
(400, 'Bad Request', '4xx', 'RFC 9110', 0, 'Client sent a malformed request.'),
(401, 'Unauthorized', '4xx', 'RFC 9110', 0, 'Authentication is required and has failed or not been provided.'),
(403, 'Forbidden', '4xx', 'RFC 9110', 0, 'Server understood the request but refuses to authorize it.'),
(404, 'Not Found', '4xx', 'RFC 9110', 0, 'Requested resource could not be found.'),
(428, 'Precondition Required', '4xx', 'RFC 6585', 0, 'Origin server requires the request to be conditional to prevent lost updates.'),
(429, 'Too Many Requests', '4xx', 'RFC 6585', 1, 'Client sent too many requests in a given amount of time (rate limiting).'),
(431, 'Request Header Fields Too Large', '4xx', 'RFC 6585', 0, 'Request header fields are too large for the server to process.'),
(451, 'Unavailable For Legal Reasons', '4xx', 'RFC 7725', 0, 'Access denied as a consequence of a legal demand.'),
(500, 'Internal Server Error', '5xx', 'RFC 9110', 1, 'Unexpected server-side error.'),
(503, 'Service Unavailable', '5xx', 'RFC 9110', 1, 'Server temporarily unable to handle the request.'),
(511, 'Network Authentication Required', '4xx', 'RFC 6585', 0, 'Client needs to authenticate to gain network access (captive portals).');

INSERT INTO services (service_id, name, team, environment, sla_target_pct) VALUES
(1, 'public-api', 'Platform', 'prod', 99.90),
(2, 'auth-gateway', 'Identity', 'prod', 99.95),
(3, 'billing-service', 'Payments', 'prod', 99.99),
(4, 'eu-content-proxy', 'Edge', 'prod', 99.50),
(5, 'legacy-redirect', 'Web', 'staging', 98.00);

INSERT INTO incident_logs (service_id, status_code, occurred_at, request_count, avg_latency_ms, resolution_note) VALUES
-- public-api (heavy 429 rate-limit activity)
(1, 429, '2026-10-03', 1420, 18.4, 'Enabled burst allowance and Retry-After header'),
(1, 429, '2026-10-12', 2380, 21.1, 'Bot traffic spike mitigated at WAF'),
(1, 429, '2026-11-04', 960, 15.7, 'Client SDK upgraded to exponential backoff'),
(1, 431, '2026-11-18', 145, 32.0, 'Oversized tracking cookies trimmed'),
(1, 503, '2026-12-01', 310, 480.5, 'Upstream cache restart'),
(1, 429, '2026-12-09', 1890, 19.3, 'Partner batch job exceeded 100 req/s quota'),

-- auth-gateway (431, 511, 401)
(2, 431, '2026-10-07', 410, 28.6, 'Bloated JWT group claims reduced'),
(2, 511, '2026-10-21', 75, 42.2, 'Corporate Wi-Fi captive portal misroute'),
(2, 401, '2026-11-09', 620, 11.4, 'Expired API tokens after key rotation'),
(2, 431, '2026-11-27', 295, 31.8, 'Duplicate SSO headers removed at ingress'),
(2, 511, '2026-12-05', 52, 39.9, 'Guest VLAN redirect check'),

-- billing-service (428 optimistic locking, 500)
(3, 428, '2026-10-15', 184, 65.3, 'Clients missing If-Match ETag header'),
(3, 428, '2026-11-02', 240, 71.0, 'Concurrent invoice update guard triggered'),
(3, 500, '2026-11-19', 38, 920.0, 'Database connection pool exhaustion'),
(3, 428, '2026-12-04', 112, 59.8, 'Webhook retry without version precondition'),
(3, 429, '2026-12-10', 430, 24.5, 'External payment gateway rate limit'),

-- eu-content-proxy (451 legal blocks, 403)
(4, 451, '2026-10-09', 530, 14.2, 'Geo-blocked articles per regional takedown order'),
(4, 451, '2026-10-28', 615, 13.8, 'Copyright notice enforcement in EU zone'),
(4, 403, '2026-11-11', 210, 16.5, 'Hotlink protection blocked scraper'),
(4, 451, '2026-11-25', 490, 14.9, 'Added Link header with rel="blocked-by"'),
(4, 451, '2026-12-08', 710, 15.1, 'Court order batch update applied'),

-- legacy-redirect (308 and 301)
(5, 308, '2026-10-04', 1250, 9.4, 'Migrated POST webhook endpoints without losing body'),
(5, 308, '2026-10-22', 980, 8.9, 'TLS enforcement keeping original HTTP method'),
(5, 301, '2026-11-06', 840, 7.6, 'Static docs moved to new domain'),
(5, 308, '2026-11-21', 1540, 10.2, 'API v1 to v2 permanent redirect rollout'),
(5, 308, '2026-12-07', 1120, 9.1, 'Staging validation of method preservation'),

-- additional recent rows for aggregation tests
(1, 428, '2026-12-11', 64, 54.0, 'PUT /config missing conditional header'),
(4, 308, '2026-12-12', 390, 10.8, 'Regional canonical URL migration');
