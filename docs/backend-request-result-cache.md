# Backend request: cache a staged query result by ID (oceanum-mcp#45)

For datamesh-server and the query engine (GitLab). Not filed there yet. This note is the proposal to agree first.

## Why

oceanum-mcp now gives every staged query a `result_id`, so later steps can reuse a result instead of re-stating its query. Those steps are `query_data`, `export_query`, `describe_result`, sandbox code and EIDOS views. Today the handle is **self-contained**: it encodes the query parameters, the datasource, a timestamp, an expiry and a digest of the caller. That works across stateless hosted instances, but it has three limits only the backend can lift:

1. **Every reuse re-runs the query.** Each step loads the data again, and on a forecast it may load a *different* cycle if one landed in between. A number derived in step 3 can then disagree with step 1.
2. **Provenance isn't authoritative.** The handle is unsigned, so its timestamp, expiry and cycle are only as trustworthy as the client holding it.
3. **No cycle at stage time.** The catalogue's `attributes.cycle` is stale (`oceanum_wave_gfs_nz_grid` reads 2026-06-16 while its data runs to 2026-12-06), so the handle can't record which cycle it read.

## What's asked

1. **`POST /oceanql/stage` (or `/oceanql/result/`) gains `persist: true`.** It materialises the result once, as Zarr for datasets or Arrow/Parquet for tables, and returns a `result_id` with an expiry (e.g. 24 h, configurable).
2. **Scoped to the creating token's identity.** Any other identity gets 404, the same as an unshared datasource.
3. **The engine records provenance with the result:** the canonical query, the datasource version or the forecast cycle actually read (the run's `cycle`, not the catalogue attribute), the engine version, the caller identity and the creation time. It is returned by `GET /oceanql/result/{id}`.
4. **Readable by ID:**
   - `GET /oceanql/result/{id}/zarr`: a Zarr store, so xarray can open it in the sandbox and EIDOS can bind to it;
   - `GET /oceanql/result/{id}?f=nc|parquet|csv`: downloads, like today's self-authenticating `/oceanql/download/` links (OCE-317 scoping applies);
   - `POST /oceanql/` with `{"result_id": ...}` in place of a query, for further filtering or aggregation.
5. **Per forecast datasource, expose the current cycle** in the datasource record (fresh, not the stale catalogue attribute).

## What changes in oceanum-mcp when it lands

A `DatameshResultStore` implementing `result_handles.ResultStore` replaces `SelfContainedStore`. The tool contracts don't change. `result_id`, `describe_result` and `provenance` keep their shape, but provenance becomes the engine's record (`"signed": true`), replays read the cached result instead of re-running the query, and `cycle_time` is filled.
