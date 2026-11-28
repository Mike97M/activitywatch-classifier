"""Pipeline coordinating ActivityWatch buckets, AFK filtering, FastClassifier, and Gemma Oracle with hierarchical subcategories."""

import bisect
from collections import defaultdict
from datetime import timedelta
import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union
from afk_filter import (
    filter_events_by_afk,
    parse_iso_timestamp,
    resolve_time_range,
    to_iso_timestamp,
)
from anonymizer import anonymizer
from aw_client import AWClient
from classifier import FastClassifier
from config import (
    DEFAULT_CLIENT_NAME,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_TARGET_BUCKET_ID,
    DEFAULT_TARGET_BUCKET_TYPE,
    LABEL_MIN_CONFIDENCE,
    LOGPROB_LABEL_MIN_CONFIDENCE,
    PIPELINE_STATS_FILE,
)
from gemma_oracle import HEURISTIC_BACKEND, GemmaOracle

logger = logging.getLogger("pipeline")

_URL_MATCH_SLACK = timedelta(seconds=2)
# classified_by of events a deferred run (defer_llm=True) left for classify_pending() to send to the LLM.
DEFERRED = "deferred"


def _norm_ts(ts: Any) -> str:
    """Normalize ISO timestamp for deduplication (+00:00 vs Z), falling back to str(ts)."""
    if not ts:
        return ""
    try:
        return to_iso_timestamp(parse_iso_timestamp(ts))
    except Exception:
        return str(ts)


def web_app_slug(source_id: str) -> str:
    """App name for events of buckets that record none (browser web watchers), from the bucket ID."""
    s = source_id.lower()
    for key, slug in (("firefox", "firefox"), ("brave", "brave"), ("chromium", "chromium"),
                      ("chrome", "chromium"), ("edge", "edge"), ("web", "browser")):
        if key in s:
            return slug
    return ""


# Saved app names for those slugs, matching the desktop window watcher's, so one browser is one app in
# ActivityWatch. The classifier keeps seeing the slug: its memory cache is keyed on "app:brave".
WEB_APP_DISPLAY = {"brave": "Brave-browser", "firefox": "Firefox", "edge": "Microsoft-edge"}


def feature_data(data: Dict[str, Any]) -> Dict[str, Any]:
    """Saved event data as the classifier saw it (display app name mapped back to the slug)."""
    slug = web_app_slug(str(data.get("source_bucket", "")))
    if slug and WEB_APP_DISPLAY.get(slug) == data.get("app"):
        return {**data, "app": slug}
    return data


def _with_label(data: Dict[str, Any], cat: str, sub: str, full: str, conf: float, by: str, reasoning: str) -> Dict[str, Any]:
    """Copy of event data carrying the classification fields written to the target bucket."""
    return {
        **data,
        "category": cat,
        "subcategory": sub,
        "full_category": full,
        "category_hierarchy": [cat, sub],
        "$category": [cat, sub],
        "confidence": round(conf, 4),
        "classified_by": by,
        "reasoning": reasoning,
    }
# Browser names as whole words: "Brave-browser", "org.mozilla.firefox", "org.chromium.Chromium" match,
# "sqlitebrowser" (DB Browser for SQLite) does not.
_BROWSER_RE = re.compile(r"(?<![a-z])(brave|firefox|librewolf|chromium|chrome|msedge|edge|opera|vivaldi|zen)(?![a-z])")
_BROWSER_FAMILY = {"chromium": "chrome", "msedge": "edge", "librewolf": "firefox"}


def browser_slug(name: str) -> Optional[str]:
    """'brave', 'firefox', 'chrome', ... for a browser app name or a web-watcher bucket id, else None."""
    m = _BROWSER_RE.search((name or "").lower())
    return _BROWSER_FAMILY.get(m.group(1), m.group(1)) if m else None


def _url_index(web_events: List[Dict[str, Any]]):
    parsed: List[Tuple[Any, Any, str]] = []
    for wb_ev in web_events:
        url = (wb_ev.get("data") or {}).get("url")
        if not url:
            continue
        try:
            st = parse_iso_timestamp(wb_ev["timestamp"])
            parsed.append((st, st + timedelta(seconds=float(wb_ev.get("duration", 0.0))), url))
        except Exception:
            continue
    if not parsed:
        return None
    parsed.sort(key=lambda x: x[0])
    lookback = max(max(et - st for st, et, _ in parsed), _URL_MATCH_SLACK)
    return [p[0] for p in parsed], parsed, lookback


def _find_url(index, ev_st, ev_et) -> Optional[str]:
    starts, parsed, lookback = index
    j = bisect.bisect_left(starts, max(ev_et, ev_st + _URL_MATCH_SLACK)) - 1
    while j >= 0 and starts[j] > ev_st - lookback:
        wb_st, wb_et, url = parsed[j]
        if max(ev_st, wb_st) < min(ev_et, wb_et) or abs(ev_st - wb_st) < _URL_MATCH_SLACK:
            return url
        j -= 1
    return None


def attach_browser_urls(
    events: List[Dict[str, Any]],
    web_events: Union[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]],
) -> None:
    """Give browser window events without a URL the URL of the web-watcher tab active at that time.

    `web_events` maps web-watcher bucket id -> events, so a Firefox window only gets Firefox tabs
    (a plain list, or a bucket without a browser name, applies to every browser).
    A tab matches if it overlaps the window event or starts within 2s of it; the latest-starting
    match wins. Web events are sorted once and searched with bisect instead of scanned per event.
    ponytail: the backward scan is bounded by the longest web event, so one hours-long tab widens it.
    """
    by_slug: Dict[Optional[str], List[Dict[str, Any]]] = defaultdict(list)
    for bucket_id, evs in (web_events.items() if isinstance(web_events, dict) else [("", web_events)]):
        by_slug[browser_slug(bucket_id)].extend(evs)
    indexes = {slug: idx for slug, evs in by_slug.items() if (idx := _url_index(evs))}
    if not indexes:
        return

    for ev in events:
        ev_data = ev.get("data", {})
        if ev_data.get("url"):
            continue
        slug = browser_slug(str(ev_data.get("app") or ""))
        if slug is None:
            continue
        try:
            ev_st = parse_iso_timestamp(ev["timestamp"])
            ev_et = ev_st + timedelta(seconds=float(ev.get("duration", 0.0)))
        except Exception:
            continue
        for key in (slug, None):  # own browser's watcher first, then browser-agnostic buckets
            if key in indexes and (url := _find_url(indexes[key], ev_st, ev_et)):
                ev_data["url"] = url
                break


class ClassificationPipeline:
    def __init__(
        self,
        aw_client: Optional[AWClient] = None,
        classifier: Optional[FastClassifier] = None,
        gemma_oracle: Optional[GemmaOracle] = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        max_streams: int = 10,
    ):
        self.aw_client = aw_client or AWClient()
        self.classifier = classifier or FastClassifier()
        self.gemma_oracle = gemma_oracle or GemmaOracle(taxonomy=self.classifier.taxonomy)
        self.confidence_threshold = confidence_threshold
        self.max_streams = max_streams

        self.last_run_stats: Dict[str, Any] = {}
        if PIPELINE_STATS_FILE.exists():
            try:
                self.last_run_stats = json.loads(PIPELINE_STATS_FILE.read_text(encoding="utf-8"))
            except Exception as e:
                logger.debug(f"Could not load previous pipeline stats: {e}")

    def run(
        self,
        source_bucket_ids: List[str],
        target_bucket_id: str = DEFAULT_TARGET_BUCKET_ID,
        limit_per_bucket: Optional[int] = None,
        time_range: Optional[str] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
        filter_afk: bool = True,
        include_audible: bool = True,
        afk_bucket_id: Optional[str] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        collect_training_data: bool = True,
        max_streams: Optional[int] = None,
        force_reclassify: bool = False,
        defer_llm: bool = False,
    ) -> Dict[str, Any]:
        """Clone events from source buckets by count or time range, filter AFK intervals, and classify.

        defer_llm: rules, memory and the fast classifier still run, but events below the threshold are
        saved with the fast guess and classified_by=DEFERRED instead of waiting for the LLM;
        classify_pending() labels them later.
        """
        active_streams = max_streams if max_streams is not None else self.max_streams
        threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else self.confidence_threshold
        )

        # Resolve time range bounds if requested (e.g. today, 24h, 7d, 30d, all)
        start_iso, end_iso = resolve_time_range(
            time_range=time_range,
            start_time=start_time,
            end_time=end_time,
        )

        # No explicit limit: everything in a requested time range (0), else the latest 150 per bucket
        fetch_limit = limit_per_bucket
        if fetch_limit is None:
            has_range = bool(start_iso or end_iso) or (
                (time_range or "").lower()
                in ("today", "24h", "last_day", "7d", "last_week", "30d", "last_month", "all")
            )
            fetch_limit = 0 if has_range else 150

        # Step 1: Ensure target bucket exists
        if progress_callback:
            progress_callback({
                "step": "init",
                "message": f"Ensuring target bucket '{target_bucket_id}' exists...",
                "percent": 5.0,
            })
        self.aw_client.create_bucket(
            bucket_id=target_bucket_id,
            bucket_type=DEFAULT_TARGET_BUCKET_TYPE,
            client_name=DEFAULT_CLIENT_NAME,
        )

        total_raw_events = 0
        total_afk_filtered = 0
        total_processed = 0
        cached_calls = 0
        fast_calls = 0
        rule_calls = 0
        gemma_calls = 0
        already_categorized_skipped = 0
        new_training_samples = 0
        afk_buckets_used: Set[str] = set()
        audible_buckets_used: Set[str] = set()
        web_events_cache: Dict[str, List[Dict[str, Any]]] = {}
        category_distribution: Dict[str, int] = {}
        subcategory_distribution: Dict[str, int] = {}
        classified_events_to_insert: List[Dict[str, Any]] = []
        recent_preview: List[Dict[str, Any]] = []

        # Step 2: Fetch and filter events across all source buckets
        all_events_to_classify: List[Tuple[str, Dict[str, Any]]] = []

        for idx, source_id in enumerate(source_bucket_ids):
            if progress_callback:
                progress_callback({
                    "step": "fetching",
                    "message": f"Fetching activities from {source_id} ({idx+1}/{len(source_bucket_ids)})...",
                    "percent": round(5.0 + (idx / max(1, len(source_bucket_ids))) * 15.0, 1),
                })
            try:
                events = self.aw_client.get_events(
                    source_id,
                    limit=fetch_limit,
                    start=start_iso,
                    end=end_iso,
                )
            except Exception as e:
                logger.error(f"Failed to fetch events from {source_id}: {e}")
                continue

            # Skip 0-duration and instantaneous focus flicker events
            events = [ev for ev in events if float(ev.get("duration", 0.0)) > 0.0]

            raw_event_count = len(events)
            total_raw_events += raw_event_count

            web_buckets = self.aw_client.find_web_buckets_for_source(source_id)

            # AFK Filtering: account for AFK bucket and only consider items when user wasn't AFK
            if filter_afk and events:
                if progress_callback:
                    progress_callback({
                        "step": "filtering_afk",
                        "message": f"Filtering idle/AFK periods for {source_id}...",
                        "percent": round(5.0 + ((idx + 0.5) / max(1, len(source_bucket_ids))) * 15.0, 1),
                    })
                # Per-device AFK resolution:
                # If afk_bucket_id is provided, ensure it belongs to the same device/hostname,
                # otherwise resolve strictly for this device to prevent phone events from being filtered by laptop AFK.
                if afk_bucket_id and afk_bucket_id.lower() not in ("auto", "none", ""):
                    all_buckets = self.aw_client.list_buckets()
                    source_info = all_buckets.get(source_id, {})
                    afk_info = all_buckets.get(afk_bucket_id, {})
                    s_host = source_info.get("hostname", "")
                    a_host = afk_info.get("hostname", "")
                    if s_host and a_host and s_host != a_host:
                        matched_afk = self.aw_client.find_afk_bucket_for_source(source_id)
                    else:
                        matched_afk = afk_bucket_id
                else:
                    matched_afk = self.aw_client.find_afk_bucket_for_source(source_id)
                if matched_afk:
                    try:
                        min_time = min(parse_iso_timestamp(ev["timestamp"]) for ev in events)
                        max_time = max(
                            parse_iso_timestamp(ev["timestamp"])
                            + timedelta(seconds=float(ev.get("duration", 0.0)))
                            for ev in events
                        )
                        buf_start = to_iso_timestamp(min_time - timedelta(minutes=15))
                        buf_end = to_iso_timestamp(max_time + timedelta(minutes=15))

                        afk_events = self.aw_client.get_events(
                            matched_afk, start=buf_start, end=buf_end, limit=0
                        )

                        # Audible tab consideration: tabs playing audio (except background music) count as active
                        audible_candidate_events: List[Dict[str, Any]] = []
                        if include_audible:
                            for wb in web_buckets:
                                if wb not in web_events_cache:
                                    try:
                                        wb_evs = self.aw_client.get_events(
                                            wb, start=buf_start, end=buf_end, limit=0
                                        )
                                        web_events_cache[wb] = wb_evs
                                    except Exception as e:
                                        logger.warning(f"Could not fetch web events from {wb}: {e}")
                                        web_events_cache[wb] = []
                                audible_candidate_events.extend(web_events_cache[wb])
                                audible_buckets_used.add(wb)

                        if afk_events or audible_candidate_events:
                            events = filter_events_by_afk(
                                events,
                                afk_events,
                                audible_events=audible_candidate_events,
                                include_audible=include_audible,
                            )
                            afk_buckets_used.add(matched_afk)
                            dropped = raw_event_count - len(events)
                            if dropped > 0:
                                total_afk_filtered += dropped
                                logger.info(
                                    f"AFK Guard: filtered out {dropped} idle/AFK events from {source_id} using {matched_afk} (include_audible={include_audible})"
                                )
                        else:
                            logger.warning(
                                f"No AFK events found in {matched_afk} between {buf_start} and {buf_end}. Keeping source events."
                            )
                    except Exception as e:
                        logger.warning(
                            f"AFK filtering failed for {source_id}: {e}. Proceeding with source events."
                        )
                else:
                    logger.info(f"No matching AFK bucket found for {source_id}. Proceeding with raw events.")

            # Browser URL Enrichment: If source bucket is a window watcher, find corresponding
            # web buckets for the same device/hostname and associate active URLs with browser window events.
            for wb in web_buckets:
                if wb not in web_events_cache:
                    try:
                        web_events_cache[wb] = self.aw_client.get_events(wb, start=start_iso, end=end_iso, limit=0)
                    except Exception as e:
                        logger.warning(f"Could not fetch web events from {wb}: {e}")
                        web_events_cache[wb] = []

            if web_buckets and events:
                attach_browser_urls(events, {wb: web_events_cache[wb] for wb in web_buckets})

            for event in events:
                all_events_to_classify.append((source_id, event))

        # Target bucket event deduplication:
        # If an event timestamp is already present in target_bucket_id, skip re-classifying it
        if not force_reclassify and all_events_to_classify:
            try:
                existing_timestamps = {
                    _norm_ts(ts)
                    for ts in self.aw_client.get_existing_target_timestamps(
                        target_bucket_id,
                        start=start_iso,
                        end=end_iso,
                    )
                }
                if existing_timestamps:
                    orig_len = len(all_events_to_classify)
                    all_events_to_classify = [
                        (s_id, ev) for s_id, ev in all_events_to_classify
                        if _norm_ts(ev.get("timestamp")) not in existing_timestamps
                    ]
                    already_categorized_skipped = orig_len - len(all_events_to_classify)
                    if already_categorized_skipped > 0:
                        logger.info(
                            f"Target Bucket Guard: Skipped {already_categorized_skipped} events already categorized in '{target_bucket_id}'"
                        )
            except Exception as e:
                logger.warning(f"Could not check existing target bucket events for deduplication: {e}")

        total_to_classify = len(all_events_to_classify)
        logger.info(f"Total active events to classify across {len(source_bucket_ids)} buckets: {total_to_classify}")

        # Step 3: Classify events
        # Pass 1: Build feature signatures, then classify the whole run in one vectorizer/model pass
        records_meta: List[Dict[str, Any]] = []
        feature_texts: List[str] = []
        event_records: List[Dict[str, Any]] = []
        events_needing_gemma: Dict[Tuple[str, str, str], List[int]] = {}
        gemma_sig_features: Dict[Tuple[str, str, str], str] = {}
        live_preview_events: List[Dict[str, Any]] = []

        for source_id, event in all_events_to_classify:
            raw_data = event.get("data", {})
            clean_data = anonymizer.sanitize_event_data(raw_data)
            app = clean_data.get("app", "")

            # If app is empty (common in web watcher buckets), infer from bucket ID
            if not app and source_id:
                app = web_app_slug(source_id)
                if app:
                    clean_data["app"] = app

            title = clean_data.get("title", "")
            if not title and app:
                title = app
                clean_data["title"] = app
            url = clean_data.get("url", "")
            feature_text = self.classifier.extract_features(clean_data)

            records_meta.append({
                "source_id": source_id,
                "event": event,
                "clean_data": clean_data,
                "app": app,
                "title": title,
                "url": url,
                "feature_text": feature_text,
            })
            feature_texts.append(feature_text)

        # Single batched inference: rules -> cache -> ML (one sparse matmul instead of N)
        batch_predictions = self.classifier.predict_batch_meta(feature_texts)

        for idx, (meta, pred) in enumerate(zip(records_meta, batch_predictions)):
            source_id = meta["source_id"]
            event = meta["event"]
            app = meta["app"]
            title = meta["title"]
            url = meta["url"]
            feature_text = meta["feature_text"]

            pred_cat = pred["category"]
            pred_subcat = pred["subcategory"]
            pred_full = pred["full_category"]
            confidence = pred["confidence"]
            source = pred["source"]

            if source == "rules":
                rule_calls += 1
                classified_by = "rules"
                reasoning = "Deterministic app/domain rule"
            elif source == "human_cache":
                cached_calls += 1
                classified_by = "human_correction_memory"
                reasoning = "Previously corrected by a human"
            elif source == "cache":
                cached_calls += 1
                classified_by = "cached_memory"
                reasoning = "Previously categorized (memory match)"
            else:
                fast_calls += 1
                classified_by = "fast_classifier"
                reasoning = f"High confidence prediction ({confidence:.2f})"

            rec = {
                **meta,
                "chosen_category": pred_cat,
                "chosen_subcategory": pred_subcat,
                "chosen_full": pred_full,
                "chosen_confidence": confidence,
                "classified_by": classified_by,
                "reasoning": reasoning,
                "needs_gemma": False,
            }

            if confidence < threshold:
                rec["needs_gemma"] = True
                sig = (app, title, url)
                events_needing_gemma.setdefault(sig, []).append(idx)
                gemma_sig_features[sig] = feature_text
            else:
                live_item = {
                    "timestamp": event.get("timestamp"),
                    "duration": event.get("duration", 0.0),
                    "app": app,
                    "title": title,
                    "url": url,
                    "category": pred_cat,
                    "subcategory": pred_subcat,
                    "full_category": pred_full,
                    "confidence": round(confidence, 3),
                    "classified_by": classified_by,
                    "reasoning": reasoning,
                    "source_bucket": source_id,
                }
                live_preview_events.insert(0, live_item)
                if len(live_preview_events) > 60:
                    live_preview_events.pop()

            event_records.append(rec)

            if progress_callback and (len(live_preview_events) > 0 and ((idx + 1) % 5 == 0 or idx == total_to_classify - 1)):
                pct = round(15.0 + (float(idx + 1) / max(1, total_to_classify)) * 15.0, 1)
                progress_callback({
                    "step": "fast_classifying",
                    "current": idx + 1,
                    "total": total_to_classify,
                    "percent": pct,
                    "message": f"Classifying activities: {idx + 1}/{total_to_classify} ({len(live_preview_events)} categorized)...",
                    "live_events": list(live_preview_events),
                    "stats": {
                        "fast_calls": fast_calls,
                        "cached_calls": cached_calls,
                        "rule_calls": rule_calls,
                        "gemma_calls": gemma_calls,
                    },
                })

        deferred_events = 0
        if defer_llm:
            for indices in events_needing_gemma.values():
                for e_idx in indices:
                    r = event_records[e_idx]
                    r["classified_by"] = DEFERRED
                    r["reasoning"] = f"Low confidence ({r['chosen_confidence']:.2f}); awaiting LLM"
                    deferred_events += 1
            events_needing_gemma = {}

        # Pass 2: Batch Gemma multi-stream parallel decoding for unique signatures
        unique_sigs = list(events_needing_gemma.keys())
        if unique_sigs:
            total_gemma_events = sum(len(indices) for indices in events_needing_gemma.values())
            logger.info(
                f"Batching {len(unique_sigs)} unique activity signatures across {total_gemma_events} events "
                f"to Gemma Oracle using multi-stream parallel decoding..."
            )
            activities_to_batch = [
                {"id": i, "app": sig[0], "title": sig[1], "url": sig[2]}
                for i, sig in enumerate(unique_sigs)
            ]

            if progress_callback:
                progress_callback({
                    "step": "gemma_batch",
                    "message": f"Evaluating {len(unique_sigs)} unique activities with Gemma multi-stream parallel decoding...",
                    "percent": 30.0,
                })

            def on_gemma_batch_progress(done_count: int, total_count: int):
                if progress_callback:
                    pct = 30.0 + (float(done_count) / max(1, total_count)) * 50.0
                    progress_callback({
                        "step": "gemma_batch",
                        "current": done_count,
                        "total": total_count,
                        "percent": round(pct, 1),
                        "message": f"Evaluating activities with Gemma: {done_count}/{total_count} ({pct:.1f}%)...",
                    })

            gemma_results = self.gemma_oracle.classify_batch(
                activities_to_batch,
                taxonomy=self.classifier.taxonomy,
                max_streams=active_streams,
                progress_callback=on_gemma_batch_progress,
            )

            for sig, gemma_res in zip(unique_sigs, gemma_results):
                cat = gemma_res.get("category", "Uncategorized")
                sub = gemma_res.get("subcategory", "General Activity")
                full = gemma_res.get("full_category", f"{cat} > {sub}")
                conf = float(gemma_res.get("confidence", 0.0))
                backend_info = gemma_res.get("backend", "oracle")
                by = f"gemma_e2b ({backend_info})"
                reas = gemma_res.get("reasoning", "")
                if backend_info == HEURISTIC_BACKEND:
                    # LLM unreachable: keep the heuristic guess, but tag it so classify_pending() retries it.
                    by = DEFERRED
                    reas = f"LLM unreachable; heuristic guess ({reas})"
                    deferred_events += len(events_needing_gemma[sig])
                
                if collect_training_data and self._learn_from_llm(gemma_sig_features[sig], gemma_res):
                    new_training_samples += 1

                # Apply to all events sharing this exact signature
                event_indices = events_needing_gemma[sig]
                gemma_calls += len(event_indices)
                for e_idx in event_indices:
                    r = event_records[e_idx]
                    r["chosen_category"] = cat
                    r["chosen_subcategory"] = sub
                    r["chosen_full"] = full
                    r["chosen_confidence"] = conf
                    r["classified_by"] = by
                    r["reasoning"] = reas
                    r["needs_gemma"] = False

                    # Push newly resolved Gemma item into live preview
                    live_item = {
                        "timestamp": r["event"].get("timestamp"),
                        "duration": r["event"].get("duration", 0.0),
                        "app": r["app"],
                        "title": r["title"],
                        "url": r["url"],
                        "category": cat,
                        "subcategory": sub,
                        "full_category": full,
                        "confidence": round(conf, 3),
                        "classified_by": by,
                        "reasoning": reas,
                        "source_bucket": r["source_id"],
                    }
                    live_preview_events.insert(0, live_item)
                    if len(live_preview_events) > 60:
                        live_preview_events.pop()

            if progress_callback:
                progress_callback({
                    "step": "gemma_batch_done",
                    "percent": 80.0,
                    "message": f"Completed Gemma evaluation ({gemma_calls} activities resolved)...",
                    "live_events": list(live_preview_events),
                    "stats": {
                        "fast_calls": fast_calls,
                        "gemma_calls": gemma_calls,
                        "cached_calls": cached_calls,
                    },
                })

            # Retraining happens once at the end of the run: same final model, ~30 fewer
            # full vectorizer refits, and nothing later in this run depends on it.

        # Pass 3: Assemble results and statistics
        for idx, rec in enumerate(event_records):
            cat = rec["chosen_category"]
            full = rec["chosen_full"]
            category_distribution[cat] = category_distribution.get(cat, 0) + 1
            subcategory_distribution[full] = subcategory_distribution.get(full, 0) + 1
            total_processed += 1

            cloned_data = _with_label(
                rec["clean_data"], cat, rec["chosen_subcategory"], full,
                rec["chosen_confidence"], rec["classified_by"], rec["reasoning"],
            )
            cloned_data["source_bucket"] = rec["source_id"]
            cloned_data["app"] = WEB_APP_DISPLAY.get(cloned_data.get("app"), cloned_data.get("app"))

            new_event = {
                "timestamp": rec["event"].get("timestamp"),
                "duration": rec["event"].get("duration", 0.0),
                "data": cloned_data,
            }
            classified_events_to_insert.append(new_event)

            if len(recent_preview) < 50:
                recent_preview.append(
                    {
                        "timestamp": rec["event"].get("timestamp"),
                        "duration": rec["event"].get("duration", 0.0),
                        "app": rec["app"],
                        "title": rec["title"],
                        "url": rec["url"],
                        "category": cat,
                        "subcategory": rec["chosen_subcategory"],
                        "full_category": full,
                        "confidence": round(rec["chosen_confidence"], 3),
                        "classified_by": rec["classified_by"],
                        "reasoning": rec["reasoning"],
                        "source_bucket": rec["source_id"],
                    }
                )

            if progress_callback and (total_processed % 5 == 0 or total_processed == total_to_classify):
                pct = 80.0 + (float(total_processed) / max(1, total_to_classify)) * 5.0
                progress_callback(
                    {
                        "step": "classifying",
                        "current": total_processed,
                        "total": total_to_classify,
                        "percent": round(pct, 1),
                        "message": f"Processed {total_processed}/{total_to_classify} activities ({cached_calls} cached, {fast_calls} fast, {gemma_calls} Gemma)...",
                        "processed": total_processed,
                        "live_events": list(live_preview_events),
                        "stats": {
                            "cached_calls": cached_calls,
                            "fast_calls": fast_calls,
                            "gemma_calls": gemma_calls,
                        },
                    }
                )

        # Batch write to ActivityWatch target bucket
        inserted_count = 0
        if classified_events_to_insert:
            if progress_callback:
                progress_callback({
                    "step": "inserting",
                    "current": total_processed,
                    "total": total_to_classify,
                    "percent": 82.0,
                    "message": f"Saving {len(classified_events_to_insert)} categorized events to ActivityWatch...",
                })
            try:
                res = self.aw_client.insert_events(target_bucket_id, classified_events_to_insert)
                inserted_count = len(res)
            except Exception as e:
                logger.error(f"Failed inserting into target bucket {target_bucket_id}: {e}")

            # Synchronize to ActivityWatch host 'classified' so events appear in the Activity tab
            if progress_callback:
                progress_callback({
                    "step": "syncing",
                    "current": total_processed,
                    "total": total_to_classify,
                    "percent": 87.0,
                    "message": "Synchronizing activities to ActivityWatch Activity tab...",
                })
            try:
                self.aw_client.sync_classified_host_bucket(classified_events_to_insert, host="classified")
            except Exception as e:
                logger.warning(f"Failed to sync classified activities to Activity tab host: {e}")

            # Synchronize taxonomy & rules into ActivityWatch settings so Activity tab categorizes them
            if progress_callback:
                progress_callback({
                    "step": "syncing_rules",
                    "current": total_processed,
                    "total": total_to_classify,
                    "percent": 91.0,
                    "message": "Syncing category rules into ActivityWatch settings...",
                })
            try:
                from category_sync import sync_taxonomy_to_activitywatch
                sync_taxonomy_to_activitywatch(self.aw_client, self.classifier)
            except Exception as e:
                logger.warning(f"Failed to auto-sync category rules to ActivityWatch: {e}")

        # Retrain fast classifier if new samples were added during batch
        if new_training_samples > 0:
            if progress_callback:
                progress_callback({
                    "step": "retraining",
                    "current": total_processed,
                    "total": total_to_classify,
                    "percent": 95.0,
                    "message": f"Retraining fast classifier with {new_training_samples} new unique samples...",
                })
            logger.info(
                f"Retraining fast classifier with {new_training_samples} new unique training samples..."
            )
            self.classifier.retrain_full()

        stats = {
            "target_bucket_id": target_bucket_id,
            "source_buckets": source_bucket_ids,
            "time_range": time_range or "count",
            "start_time": start_iso,
            "end_time": end_iso,
            "limit_per_bucket": fetch_limit,
            "afk_filtering_enabled": filter_afk,
            "afk_buckets_used": sorted(list(afk_buckets_used)),
            "audible_filtering_enabled": include_audible,
            "audible_buckets_used": sorted(list(audible_buckets_used)),
            "total_raw_events_fetched": total_raw_events,
            "afk_events_filtered_out": total_afk_filtered,
            "total_events_processed": total_processed,
            "events_saved_to_new_bucket": inserted_count,
            "already_categorized_events_skipped": already_categorized_skipped,
            "cached_memory_calls": cached_calls,
            "fast_classifier_calls": fast_calls,
            "rule_calls": rule_calls,
            "gemma_oracle_calls": gemma_calls,
            "deferred_events": deferred_events,
            "confidence_threshold": threshold,
            "label_min_confidence": LABEL_MIN_CONFIDENCE,
            "logprob_label_min_confidence": LOGPROB_LABEL_MIN_CONFIDENCE,
            "new_training_samples_added": new_training_samples,
            "category_distribution": category_distribution,
            "subcategory_distribution": subcategory_distribution,
            "recent_preview": recent_preview,
            "classifier_stats": self.classifier.get_stats(),
        }
        self.last_run_stats = stats
        try:
            PIPELINE_STATS_FILE.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        except Exception as e:
            logger.debug(f"Could not persist pipeline stats: {e}")

        if progress_callback:
            progress_callback({
                "step": "completed",
                "current": total_processed,
                "total": total_to_classify,
                "percent": 100.0,
                "message": f"Successfully classified {total_processed} activities!",
                "results": stats,
                "live_events": recent_preview[:50],
            })

        return stats

    def _learn_from_llm(self, feature_text: str, res: Dict[str, Any]) -> bool:
        """Add a training sample ONLY from a confident real LLM result; a low-confidence guess or a
        heuristic fallback (LLM down/timeout) must not become a permanent cached label."""
        min_conf = LOGPROB_LABEL_MIN_CONFIDENCE if res.get("confidence_source") == "logprobs" else LABEL_MIN_CONFIDENCE
        if float(res.get("confidence", 0.0)) < min_conf or res.get("backend") == HEURISTIC_BACKEND:
            return False
        return self.classifier.add_training_sample(
            feature_text=feature_text,
            category=res.get("category", "Uncategorized"),
            subcategory=res.get("subcategory", "General Activity"),
            source="gemma_e2b",
            retrain_now=False,
            retrain_batch_size=0,
        )

    def classify_pending(
        self,
        target_bucket_id: str = DEFAULT_TARGET_BUCKET_ID,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        max_streams: Optional[int] = None,
        collect_training_data: bool = True,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Send the events a deferred run left in the target bucket to the LLM and replace them with labelled copies."""
        events = self.aw_client.get_events(target_bucket_id, limit=-1, start=start_time, end=end_time)
        by_sig: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
        for ev in events:
            d = ev.get("data") or {}
            if d.get("classified_by") == DEFERRED:
                by_sig.setdefault((d.get("app", ""), d.get("title", ""), d.get("url", "")), []).append(ev)
        sigs = list(by_sig)

        def on_progress(done: int, total: int):
            if progress_callback:
                pct = 5.0 + done / max(1, total) * 85.0
                progress_callback({"step": "gemma_batch", "current": done, "total": total, "percent": round(pct, 1),
                                   "message": f"Labelling deferred activities with the LLM: {done}/{total}..."})

        results = self.gemma_oracle.classify_batch(
            [{"id": i, "app": a, "title": t, "url": u} for i, (a, t, u) in enumerate(sigs)],
            taxonomy=self.classifier.taxonomy,
            max_streams=max_streams or self.max_streams,
            progress_callback=on_progress,
        ) if sigs else []

        replacements: List[Dict[str, Any]] = []
        old_ids: List[int] = []
        new_samples = 0
        for sig, res in zip(sigs, results):
            backend = res.get("backend", "oracle")
            if backend == HEURISTIC_BACKEND:
                continue  # LLM unreachable: leave these deferred for the next attempt
            cat = res.get("category", "Uncategorized")
            sub = res.get("subcategory", "General Activity")
            full = res.get("full_category", f"{cat} > {sub}")
            conf = float(res.get("confidence", 0.0))
            for ev in by_sig[sig]:
                data = _with_label(ev["data"], cat, sub, full, conf, f"gemma_e2b ({backend})", res.get("reasoning", ""))
                replacements.append({"timestamp": ev["timestamp"], "duration": ev.get("duration", 0.0), "data": data})
                old_ids.append(ev["id"])
            feature_text = self.classifier.extract_features(feature_data(by_sig[sig][0]["data"]))
            if collect_training_data and self._learn_from_llm(feature_text, res):
                new_samples += 1

        # Insert before deleting: a failure part-way leaves a duplicate event, never a missing one.
        if replacements:
            self.aw_client.insert_events(target_bucket_id, replacements)
            for event_id in old_ids:
                self.aw_client.delete_event(target_bucket_id, event_id)
            # No re-sync to the "classified" host: the deferred run already put these events there, a
            # second insert would count their time twice, and ActivityWatch categorizes them by rules anyway.
        if new_samples:
            self.classifier.retrain_full()
        if replacements:
            try:
                from category_sync import sync_taxonomy_to_activitywatch
                sync_taxonomy_to_activitywatch(self.aw_client, self.classifier)
            except Exception as e:
                logger.warning(f"Failed to auto-sync category rules to ActivityWatch: {e}")

        deferred_total = sum(len(evs) for evs in by_sig.values())
        return {
            "target_bucket_id": target_bucket_id,
            "deferred_events_found": deferred_total,
            "unique_activities_sent_to_llm": len(sigs),
            "events_labelled": len(replacements),
            "still_deferred": deferred_total - len(replacements),
            "new_training_samples_added": new_samples,
        }
