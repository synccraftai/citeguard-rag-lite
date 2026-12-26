# API Rate Limits and Retry Specification (API-RL-v3)

## Tier Quotas
Standard tier workspaces allow 60 requests per minute (RPM) and 100,000 tokens per minute (TPM). Growth tier workspaces allow 300 RPM and 500,000 TPM. Enterprise tier workspaces start at 1,500 RPM with configurable burst ceilings up to 3,000 RPM for 10 seconds.

## Maximum Payload Sizes
JSON request bodies may not exceed 2 MB per call. Document ingestion endpoints accept single files up to 15 MB and up to 100 pages per PDF. Requests exceeding payload ceilings return HTTP 413 Payload Too Large immediately and do not count against TPM quotas.

## Handling HTTP 429 and 5xx Responses
When a caller exceeds RPM or TPM quotas, the gateway responds with HTTP 429 Too Many Requests and a `Retry-After` header measured in seconds. Clients must apply exponential backoff starting at 1 second, doubling to a maximum of 60 seconds, with jitter up to 20 percent. Transient HTTP 502, 503, and 504 errors may be retried up to 3 times using the same `Idempotency-Key` header.

## Idempotency Window
Stored `Idempotency-Key` response records remain valid for 24 hours. Submitting the exact same key with a modified request body returns HTTP 409 Conflict.
