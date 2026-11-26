# Learning Guide: Vision Language Models & Provider Architecture

This guide explains the core AI Engineering concepts implemented in **Phase 3** of the Drone Security Analyst Agent, using concrete references from our codebase.

---

## 1. What Is a Vision Language Model (VLM)?

A **Vision Language Model (VLM)** is a multimodal neural model trained to jointly reason over visual inputs (images/video frames) and text instructions, producing structured or natural-language outputs. Unlike traditional single-purpose classifiers, a VLM can interpret scene context, object relationships, attributes (color, clothing, vehicle style), and activities (e.g., `"parked_near_gate"` vs. `"loitering_near_fence"`) in a single pass.

In this project, the VLM is treated strictly as a **stateless per-frame perception sensor** (`src/drone_security/vision/`), not as the source of persistent object identities or security alert decisions.

---

## 2. How Gemini Processes Images

In `src/drone_security/vision/gemini_vision_provider.py`, each sampled video frame (`FramePacket`) is:
1. JPEG-encoded via OpenCV (`_encode_frame_jpeg`) or loaded from the saved snapshot path (`frame.image_path`).
2. Packaged as a multimodal byte part using the official `google-genai` SDK (`types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg")`) alongside a dynamic frame prompt (`build_frame_prompt` in `src/drone_security/vision/prompts.py`).
3. Sent to the configured Gemini model (`GEMINI_VLM_MODEL`, defaulting to `gemini-3.8-flash`) with `VLM_SYSTEM_INSTRUCTION` instructing the model to report only observable facts in the single image and flag visual ambiguity.

---

## 3. Object Detection vs. Visual Reasoning

| Dimension | Classical Object Detection | Visual Reasoning (VLM) | How Our System Combines Both |
|---|---|---|---|
| **Output** | Class label + bounding box + raw score | Scene summary + attributes + activities + uncertainty context | `RawDetection` captures `category`, `sub_label`, `dominant_color`, `appearance_descriptors`, `activity`, `bbox`, and `visibility`. |
| **Strength** | Fast, localized bounding boxes | Rich semantic context (e.g., `"high_vis_vest"`, `"reversing_along_driveway"`) | Phase 2 OpenCV helpers compute deterministic blur, brightness, and HSV color crops; Phase 3 VLM adds semantic reasoning. |
| **Limitation** | No activity or contextual semantics | Uncalibrated confidence; risk of identity hallucination across frames | `classify_certainty()` downgrades blurry/low-light/occluded sightings to `uncertain`, and Phase 4 handles tracking/Re-ID deterministically. |

---

## 4. How Provider Abstraction Works

Downstream modules (`pipeline`, `context`, `storage`, `api`) never import `google-genai` or Gemini-specific classes. Instead, they depend solely on the abstract base class `VisionAnalyzer` in `src/drone_security/vision/base.py`:

```python
class VisionAnalyzer(ABC):
    def analyze_frame(self, frame_packet: FramePacket, *, image_bgr=None) -> FrameAnalysis: ...
    @abstractmethod
    def _analyze_uncached(self, frame_packet: FramePacket, *, image_bgr=None) -> FrameAnalysis: ...
```

Two concrete providers implement this contract:
- **`GeminiVisionProvider`** (`gemini_vision_provider.py`): Calls the Gemini API when `VLM_PROVIDER=gemini`.
- **`SimulationVisionProvider`** (`sim_vision_provider.py`): Runs deterministically without an API key when `VLM_PROVIDER=simulation`.

`create_vision_analyzer()` in `src/drone_security/vision/factory.py` selects the implementation at runtime via `VLMConfig` environment variables, and `VisionAnalyzer.analyze_frame()` enforces frame-content SHA-256 caching (`compute_frame_digest`) and metadata preservation identically for both providers.

---

## 5. How Structured Outputs Work

Free-form text responses from LLMs are fragile to parse and prone to schema drift. `GeminiVisionProvider` uses Gemini's **Controlled Generation / Structured Outputs** in `_call_with_retry`:

```python
gen_config = genai_types.GenerateContentConfig(
    system_instruction=VLM_SYSTEM_INSTRUCTION,
    temperature=self._config.temperature,
    max_output_tokens=self._config.max_output_tokens,
    response_mime_type="application/json",
    response_schema=_GeminiFramePayload,
)
```

Supplying `_GeminiFramePayload` constrains token generation to valid JSON matching the expected fields—while intentionally **omitting** `track_id`, `entity_id`, and alert verdict fields so the VLM cannot invent persistent identities or declare security incidents.

---

## 6. How Pydantic Validates Model Responses

Structured output constraints reduce syntax errors, but the application still treats model output as untrusted external data:
1. `_GeminiFramePayload.model_validate_json(raw_json)` validates types, non-empty strings, enum values (`ObjectCategory`, `VisibilityCondition`), and score bounds (`0.0 <= visual_score <= 1.0`), with `extra="ignore"` dropping any unrequested fields.
2. `BoundingBox(ymin=..., xmin=..., ymax=..., xmax=...)` in `src/drone_security/schemas/vision.py` verifies `ymin < ymax` and `xmin < xmax` within `[0.0, 1.0]`.
3. `classify_certainty(...)` deterministically combines `visual_score`, `visibility`, `is_uncertain`, and Phase 2 `FrameQuality` (`is_blurry`, `is_low_light`) into `CertaintyStatus.CONFIRMED` vs. `CertaintyStatus.UNCERTAIN`.
4. Every `RawDetection` explicitly sets `confidence_is_calibrated=False` and binds `supporting_frame_ids=[frame.frame_id]`.

---

## 7. How API Errors Are Handled

Real-world VLM endpoints experience rate limits (`429`), transient `5xx` outages, network drops, and request timeouts. `GeminiVisionProvider._call_with_retry` separates transient failures from permanent errors:
- **Retryable errors** (`TimeoutError`, `ConnectionError`, HTTP `408`, `429`, `500`, `502`, `503`, `504`): Retried up to `GEMINI_VLM_MAX_RETRIES` times with bounded exponential backoff (`min(retry_max_delay_sec, retry_base_delay_sec * 2**attempt)`).
- **Non-retryable errors** (`401`/`403` invalid API key, `400` bad request, empty payload, invalid JSON, or invalid bounding box): Fail fast and raise `VisionProviderError` with structured diagnostic `details` (`frame_id`, `model_name`, `error_type`).
- **Missing Credentials**: `VLMConfig.resolve_api_key()` raises `ConfigurationError` when `VLM_PROVIDER=gemini` and neither `GEMINI_VLM_API_KEY` nor `GEMINI_API_KEY` is configured—while `VLM_PROVIDER=simulation` operates completely offline.
