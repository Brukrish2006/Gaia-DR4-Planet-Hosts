"""Small helpers: line-by-line printing (kind to flaky VPN links) and retries for
an overloaded archive (HTTP 503 etc.)."""
import sys
import time


def emit(text, delay=0.02):
    """Print one short line at a time."""
    for line in str(text).splitlines():
        print(line[:200], flush=True)
        time.sleep(delay)


def retry(fn, what="query", tries=8, wait=20):
    """Call fn(); on failure wait wait*i seconds and try again (up to `tries`)."""
    for i in range(1, tries + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - archive errors come in many types
            first = (str(e).splitlines() or [type(e).__name__])[0][:150]
            if i == tries:
                emit(f"{what}: giving up after {tries} tries: {first}")
                raise
            emit(f"{what} failed ({first}); retry {i}/{tries - 1} in {wait * i}s")
            time.sleep(wait * i)


def tap_async(service, adql, timeout=3600, poll=5, raw=False, strict=True):
    """Submit an async TAP job, poll its phase until it finishes (own loop, so it does
    not depend on pyvo's wait() semantics), return a pandas DataFrame
    (or the astropy Table if raw=True, e.g. when the result has array columns)."""
    job = service.submit_job(adql)
    job.run()
    t0, last = time.time(), 0
    fails = 0
    while True:
        try:
            phase = job.phase            # a busy archive sometimes times out here
            fails = 0
        except Exception as e:  # noqa: BLE001
            fails += 1
            if fails > 8:
                raise
            emit(f"  (status check failed: {str(e)[:80]}; trying again)")
            time.sleep(15)
            continue
        if phase == "COMPLETED":
            break
        if phase in ("ERROR", "ABORTED"):
            job.raise_if_error()
            raise RuntimeError(f"TAP job ended in phase {phase}")
        waited = time.time() - t0
        if waited > timeout:
            try:
                job.abort()
            except Exception:  # noqa: BLE001
                pass
            raise TimeoutError(f"TAP job still {phase} after {int(waited)} s")
        if waited - last >= 120:
            emit(f"  ...job {phase}, {int(waited)} s elapsed")
            last = waited
        time.sleep(poll)
    res = job.fetch_result()
    status = getattr(res, "_status", ("",))
    if strict and status and str(status[0]).lower() == "overflow":
        # the server cut the result short (row limit): never accept a partial answer
        raise RuntimeError("Cannot execute query: result truncated by the server (overflow); "
                           "split the query")
    table = res.to_table()
    return table if raw else table.to_pandas()


def tap_columns(service, table, is_async=True):
    q = f"SELECT column_name FROM TAP_SCHEMA.columns WHERE table_name = '{table}'"
    if is_async:
        df = tap_async(service, q, timeout=600)
    else:
        df = service.search(q).to_table().to_pandas()
    return sorted(str(c) for c in df["column_name"])


def pick(cols, preferred, patterns, what):
    """Choose a column: first preferred name present, else a unique regex match."""
    import re
    low = {c.lower(): c for c in cols}
    for p in preferred:
        if p.lower() in low:
            return low[p.lower()]
    bad = r"error|fap|segments|outlier|num_|_err|time"
    cand = [c for c in cols if any(re.search(p, c, re.I) for p in patterns)
            and not re.search(bad, c, re.I)]
    if len(cand) == 1:
        return cand[0]
    emit(f"Cannot choose the {what} column automatically. Candidates: {cand}")
    emit("Set PERIOD_COL / AMP_COL by hand in CONFIG at the top of 01_fetch.py.")
    sys.exit(1)


def split_on_timeout(fetch, lo, hi, min_width=100_000):
    """fetch(lo, hi) -> DataFrame.  The Gaia archive aborts anonymous queries that run
    longer than 60 s; if that happens, split the range in halves and try each half."""
    import pandas as pd
    try:
        return fetch(lo, hi)
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        slow = "Maximum execution time" in msg or "Cannot execute query" in msg
        if slow and hi - lo > min_width:
            mid = (lo + hi) // 2
            emit(f"  slice {lo}-{hi} too heavy for the server; splitting")
            return pd.concat([split_on_timeout(fetch, lo, mid, min_width),
                              split_on_timeout(fetch, mid, hi, min_width)], ignore_index=True)
        raise


# ---- hard network timeouts (added 21 Dec 2026) -------------------------------
# pyvo makes some requests with no timeout; a connection that silently dies
# (VPN drop, server reset) then blocks the script forever.  Give every HTTP
# request a 30 s connect / 300 s read-inactivity limit so it fails and is retried.
import requests as _rq

_orig_request = _rq.Session.request


def _request_with_timeout(self, method, url, **kw):
    if kw.get("timeout") is None:
        kw["timeout"] = (30, 300)
    return _orig_request(self, method, url, **kw)


_rq.Session.request = _request_with_timeout
