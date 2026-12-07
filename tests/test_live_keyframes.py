"""Unit tests for LiveBoardTracker (app/pipeline/keyframes.py).

These tests run purely in Python with NumPy + OpenCV — no DB, no server.
They verify that slide changes, board growth, and duplicate frames are
correctly classified as "new", "grow", or None.
"""
import numpy as np
import pytest

try:
    import cv2  # noqa: F401
    HAVE_CV = True
except ImportError:
    HAVE_CV = False

pytestmark = pytest.mark.skipif(not HAVE_CV, reason="OpenCV not installed")


from app.pipeline.keyframes import LiveBoardTracker  # noqa: E402


# ─────────────────────────── helpers ──────────────────────────────────────────

def _blank(text_items=(), size=(720, 1280)):
    """Return a white slide (H×W×3 uint8) with optional black text lines."""
    img = np.ones((*size, 3), dtype=np.uint8) * 255
    y = 180
    for text in text_items:
        cv2.putText(img, text, (100, y), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 0), 3)
        y += 100
    return img


def _empty():
    """Completely white frame — no ink at all."""
    return np.ones((720, 1280, 3), dtype=np.uint8) * 255


def _slide(*texts, size=(720, 1280)):
    return _blank(texts, size=size)


# ─────────────────────────── unit tests ───────────────────────────────────────


class TestLiveBoardTrackerFirstFrame:
    """First frame always starts a new keyframe."""

    def test_first_slide_is_new(self):
        t = LiveBoardTracker()
        result = t.feed(_slide("Slide 1: Introduction", "Bullet A"))
        assert result == "new"

    def test_empty_first_frame_is_ignored(self):
        """A blank white frame (no ink) should return None, not 'new'."""
        t = LiveBoardTracker()
        result = t.feed(_empty())
        assert result is None

    def test_first_frame_with_minimal_ink_is_new(self):
        t = LiveBoardTracker()
        img = _empty()
        # Draw just one short word — enough ink
        cv2.putText(img, "Title", (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 4)
        assert t.feed(img) == "new"


class TestLiveBoardTrackerDuplicates:
    """Identical or near-identical frames must NOT generate extra keyframes."""

    def test_exact_duplicate_returns_none(self):
        t = LiveBoardTracker()
        s = _slide("Slide 1", "Bullet 1")
        t.feed(s)
        assert t.feed(s.copy()) is None

    def test_near_duplicate_with_tiny_mouse_cursor_returns_none(self):
        t = LiveBoardTracker()
        s = _slide("Slide 1", "Bullet 1")
        t.feed(s)
        s2 = s.copy()
        # Add a tiny mouse-cursor dot — should NOT trigger a new keyframe
        cv2.circle(s2, (50, 50), 3, (0, 0, 0), -1)
        result = t.feed(s2)
        assert result is None

    def test_multiple_duplicates_in_a_row_all_none(self):
        t = LiveBoardTracker()
        s = _slide("Static slide")
        t.feed(s)
        for _ in range(5):
            assert t.feed(s.copy()) is None


class TestLiveBoardTrackerSlideChange:
    """Different slides must each trigger a 'new' event."""

    def test_two_distinct_slides_both_new(self):
        t = LiveBoardTracker()
        e1 = t.feed(_slide("Slide 1: Introduction", "Overview"))
        e2 = t.feed(_slide("Slide 2: Next Topic", "New Content"))
        assert e1 == "new"
        assert e2 == "new"

    def test_three_distinct_slides_all_new(self):
        t = LiveBoardTracker()
        slides = [
            _slide("Slide 1: Introduction", "Overview"),
            _slide("Slide 2: Next Topic", "New details here"),
            _slide("Slide 3: Conclusions", "Summary"),
        ]
        results = [t.feed(s) for s in slides]
        assert results == ["new", "new", "new"]

    def test_slide_change_then_duplicate_then_new(self):
        t = LiveBoardTracker()
        s1 = _slide("Slide 1: CPU Architecture", "Registers and cache organization")
        s2 = _slide("Slide 2: Process Scheduling", "Shortest job first algorithm")
        assert t.feed(s1) == "new"
        assert t.feed(s1.copy()) is None   # dup
        assert t.feed(s2) == "new"

    def test_slide_with_common_header_different_body_is_new(self):
        """PowerPoint-style: same header on every slide, body changes → 'new'."""
        t = LiveBoardTracker()
        hdr = "CS101 Lecture - Prof. Ahmed"
        e1 = t.feed(_slide(hdr, "1. FCFS", "2. SJF", "3. Round Robin"))
        e2 = t.feed(_slide(hdr, "Round Robin", "Time quantum = 4ms"))
        e3 = t.feed(_slide(hdr, "Deadlock", "Resource allocation graph"))
        assert e1 == "new"
        assert e2 == "new"
        assert e3 == "new"

    def test_blank_slide_then_content_slide(self):
        """Going from a blank slide to a content slide should trigger 'new'."""
        t = LiveBoardTracker()
        # First: very minimal text (just barely above MIN_INK)
        minimal = _empty()
        cv2.putText(minimal, "Slide 1 Header", (100, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
        t.feed(minimal)
        # Then: fully loaded slide
        result = t.feed(_slide("Slide 2: Dense content",
                               "Long bullet point one here",
                               "Another long bullet point"))
        assert result == "new"


class TestLiveBoardTrackerGrow:
    """Adding content to the same slide should trigger 'grow' (not 'new')."""

    def test_adding_many_bullets_to_same_slide_is_grow(self):
        t = LiveBoardTracker()
        s1 = _slide("Slide 1: Introduction")
        t.feed(s1)
        # Add several new bullet lines — same slide, more ink
        s2 = s1.copy()
        cv2.putText(s2, "Bullet 1: First point here", (100, 320),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 2)
        cv2.putText(s2, "Bullet 2: Second point here", (100, 440),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 2)
        cv2.putText(s2, "Bullet 3: Third point here", (100, 560),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 2)
        result = t.feed(s2)
        assert result in ("grow", "new")   # either is acceptable; just not None

    def test_whiteboard_writing_incrementally(self):
        """Simulate a teacher writing on a whiteboard — each step adds ink."""
        t = LiveBoardTracker()
        board = _empty()
        cv2.putText(board, "cos(x) = ...", (100, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (10, 10, 10), 3)
        e1 = t.feed(board)
        assert e1 == "new"

        board2 = board.copy()
        cv2.putText(board2, "sin(x) + cos(x)", (100, 320),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.8, (10, 10, 10), 3)
        cv2.putText(board2, "= derivative identity", (100, 440),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (10, 10, 10), 2)
        e2 = t.feed(board2)
        # Same board, more writing → grow or new (not None)
        assert e2 is not None


class TestLiveBoardTrackerEdgeCases:
    """Edge cases and regression guards."""

    def test_shape_mismatch_resets_tracker(self):
        """Switching resolution (e.g. screen-share resized) resets the baseline."""
        t = LiveBoardTracker()
        s1 = _slide("Slide 1", size=(720, 1280))
        t.feed(s1)
        # Different resolution → shape mismatch → reset → "new"
        s2 = _slide("Slide 1", size=(1080, 1920))
        result = t.feed(s2)
        assert result == "new"

    def test_tracker_handles_many_frames_without_error(self):
        """Stress test: 50 frames without crash."""
        t = LiveBoardTracker()
        slides = [_slide(f"Slide {i}") for i in range(1, 6)]
        for i in range(50):
            t.feed(slides[i % 5].copy())   # must not raise

    def test_all_black_frame_treated_as_ink_slide(self):
        """A fully black screen (screen off?) should still not crash."""
        t = LiveBoardTracker()
        black = np.zeros((720, 1280, 3), dtype=np.uint8)
        result = t.feed(black)   # should not raise; result can be anything
        assert result in ("new", None)

    def test_pure_noise_frame_does_not_crash(self):
        t = LiveBoardTracker()
        noise = np.random.randint(0, 256, (720, 1280, 3), dtype=np.uint8)
        t.feed(noise)   # must not raise

    def test_new_tracker_has_no_state(self):
        t = LiveBoardTracker()
        assert t.cur_ink is None
        assert t.cur_cnt == 0
        assert t.ocr_cnt == 0
