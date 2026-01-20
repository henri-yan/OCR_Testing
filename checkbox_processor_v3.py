"""
Checkbox Field Processor v3 - Auto-tuning & Debug Visualization

New features:
1. Auto-tuning: Analyzes document to suggest optimal clustering parameters
2. Debug mode: Visualizes clustering decisions and spatial relationships
"""

import json
import statistics
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from collections import defaultdict


@dataclass
class BoundingBox:
    """Normalized bounding box (0-1 coordinates)"""
    x: float
    y: float
    width: float
    height: float

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def bottom(self) -> float:
        return self.y + self.height

    @property
    def center_x(self) -> float:
        return self.x + self.width / 2

    @property
    def center_y(self) -> float:
        return self.y + self.height / 2


@dataclass
class Checkbox:
    """A single checkbox element"""
    id: str
    page: int
    label: str
    bbox: BoundingBox
    status: str

    @property
    def is_selected(self) -> bool:
        return self.status == "SELECTED"


@dataclass
class TextLine:
    """A line of text"""
    id: str
    page: int
    text: str
    bbox: BoundingBox
    confidence: float


@dataclass
class CheckboxCluster:
    """A group of related checkboxes forming a single field"""
    page: int
    checkboxes: List[Checkbox]
    cluster_type: str = "unknown"
    question: Optional[str] = None
    selected_values: List[str] = field(default_factory=list)
    debug_info: Dict = field(default_factory=dict)

    @property
    def y_center(self) -> float:
        return sum(c.bbox.center_y for c in self.checkboxes) / len(self.checkboxes)

    @property
    def x_min(self) -> float:
        return min(c.bbox.x for c in self.checkboxes)

    @property
    def x_max(self) -> float:
        return max(c.bbox.right for c in self.checkboxes)


# =============================================================================
# EXTRACTION
# =============================================================================

def extract_data(data: dict) -> Tuple[List[Checkbox], List[TextLine]]:
    """Extract checkboxes and text lines from Textract response"""
    blocks_by_id = {b['Id']: b for b in data['Blocks']}
    checkboxes = []
    text_lines = []

    kv_sets = [b for b in data['Blocks']
               if b['BlockType'] == 'KEY_VALUE_SET' and 'KEY' in b.get('EntityTypes', [])]

    for key_block in kv_sets:
        page = key_block.get('Page', 1)
        for rel in key_block.get('Relationships', []):
            if rel['Type'] == 'VALUE':
                for val_id in rel['Ids']:
                    val_block = blocks_by_id.get(val_id)
                    if not val_block:
                        continue
                    for val_rel in val_block.get('Relationships', []):
                        if val_rel['Type'] == 'CHILD':
                            for child_id in val_rel['Ids']:
                                child = blocks_by_id.get(child_id)
                                if child and child['BlockType'] == 'SELECTION_ELEMENT':
                                    label = _get_block_text(key_block, blocks_by_id)
                                    bb = child['Geometry']['BoundingBox']
                                    checkboxes.append(Checkbox(
                                        id=child['Id'],
                                        page=page,
                                        label=label,
                                        bbox=BoundingBox(bb['Left'], bb['Top'], bb['Width'], bb['Height']),
                                        status=child['SelectionStatus']
                                    ))

    for block in data['Blocks']:
        if block['BlockType'] == 'LINE':
            bb = block['Geometry']['BoundingBox']
            text_lines.append(TextLine(
                id=block['Id'],
                page=block.get('Page', 1),
                text=block.get('Text', ''),
                bbox=BoundingBox(bb['Left'], bb['Top'], bb['Width'], bb['Height']),
                confidence=block.get('Confidence', 0)
            ))

    return checkboxes, text_lines


def _get_block_text(key_block: dict, blocks_by_id: dict) -> str:
    words = []
    for rel in key_block.get('Relationships', []):
        if rel['Type'] == 'CHILD':
            for child_id in rel['Ids']:
                word = blocks_by_id.get(child_id)
                if word and word['BlockType'] == 'WORD':
                    words.append(word.get('Text', ''))
    return ' '.join(words).strip()


# =============================================================================
# AUTO-TUNING
# =============================================================================

@dataclass
class AutoTuneResult:
    """Results from auto-tuning analysis"""
    suggested_y_tolerance: float
    suggested_x_gap_threshold: float
    y_gap_analysis: Dict
    x_gap_analysis: Dict
    confidence: str  # "high", "medium", "low"
    notes: List[str]


def auto_tune_parameters(checkboxes: List[Checkbox], debug: bool = False) -> AutoTuneResult:
    """
    Analyze checkbox positions to suggest optimal clustering parameters.

    Algorithm:
    1. Compute all Y-gaps between consecutive checkboxes (sorted by Y)
    2. Find the natural break point that separates "same row" from "different row"
    3. Similarly for X-gaps to find "same cluster" vs "different cluster"

    Uses gap analysis: looks for a bimodal distribution where small gaps = same group,
    large gaps = different groups.
    """
    notes = []

    if len(checkboxes) < 2:
        return AutoTuneResult(
            suggested_y_tolerance=0.02,
            suggested_x_gap_threshold=0.08,
            y_gap_analysis={},
            x_gap_analysis={},
            confidence="low",
            notes=["Too few checkboxes to analyze"]
        )

    # Group by page for analysis
    by_page = defaultdict(list)
    for cb in checkboxes:
        by_page[cb.page].append(cb)

    all_y_gaps = []
    all_x_gaps = []

    for page, page_cbs in by_page.items():
        # Sort by Y to find row gaps
        sorted_by_y = sorted(page_cbs, key=lambda c: c.bbox.y)
        for i in range(1, len(sorted_by_y)):
            gap = sorted_by_y[i].bbox.y - sorted_by_y[i-1].bbox.y
            all_y_gaps.append(gap)

        # For X gaps, first group by approximate Y, then measure X gaps within each row
        y_tolerance_estimate = 0.025  # Initial estimate
        rows = _group_by_y(page_cbs, y_tolerance_estimate)

        for row in rows:
            if len(row) > 1:
                sorted_by_x = sorted(row, key=lambda c: c.bbox.x)
                for i in range(1, len(sorted_by_x)):
                    gap = sorted_by_x[i].bbox.x - sorted_by_x[i-1].bbox.right
                    all_x_gaps.append(gap)

    # Analyze Y gaps
    y_analysis = _analyze_gaps(all_y_gaps, "Y")

    # Analyze X gaps
    x_analysis = _analyze_gaps(all_x_gaps, "X")

    # Determine suggested values
    if y_analysis["suggested_threshold"]:
        suggested_y = y_analysis["suggested_threshold"]
    else:
        suggested_y = 0.02  # Default
        notes.append("Could not determine Y threshold from data, using default 0.02")

    if x_analysis["suggested_threshold"]:
        suggested_x = x_analysis["suggested_threshold"]
    else:
        suggested_x = 0.08  # Default
        notes.append("Could not determine X threshold from data, using default 0.08")

    # Determine confidence
    if y_analysis["bimodal"] and x_analysis["bimodal"]:
        confidence = "high"
    elif y_analysis["bimodal"] or x_analysis["bimodal"]:
        confidence = "medium"
    else:
        confidence = "low"
        notes.append("Gap distributions not clearly bimodal - manual tuning may be needed")

    if debug:
        notes.append(f"Y gaps found: {len(all_y_gaps)}, X gaps found: {len(all_x_gaps)}")

    return AutoTuneResult(
        suggested_y_tolerance=round(suggested_y, 4),
        suggested_x_gap_threshold=round(suggested_x, 4),
        y_gap_analysis=y_analysis,
        x_gap_analysis=x_analysis,
        confidence=confidence,
        notes=notes
    )


def _group_by_y(checkboxes: List[Checkbox], tolerance: float) -> List[List[Checkbox]]:
    """Quick grouping by Y for X-gap analysis"""
    if not checkboxes:
        return []

    sorted_cbs = sorted(checkboxes, key=lambda c: c.bbox.y)
    groups = []
    current = [sorted_cbs[0]]
    current_y = sorted_cbs[0].bbox.y

    for cb in sorted_cbs[1:]:
        if abs(cb.bbox.y - current_y) <= tolerance:
            current.append(cb)
        else:
            groups.append(current)
            current = [cb]
            current_y = cb.bbox.y

    if current:
        groups.append(current)

    return groups


def _analyze_gaps(gaps: List[float], axis: str) -> Dict:
    """
    Analyze a list of gaps to find natural clustering threshold.

    Looks for bimodal distribution: small gaps (same group) vs large gaps (different groups).
    Uses percentile analysis and outlier filtering for robustness.
    """
    if not gaps:
        return {
            "count": 0,
            "bimodal": False,
            "suggested_threshold": None,
            "distribution": {}
        }

    gaps = sorted(gaps)

    # Basic stats
    min_gap = min(gaps)
    max_gap = max(gaps)
    mean_gap = statistics.mean(gaps)
    median_gap = statistics.median(gaps)

    # Filter out extreme outliers (likely page transitions or errors)
    # Use IQR method: keep values within Q1 - 1.5*IQR to Q3 + 1.5*IQR
    q1_idx = len(gaps) // 4
    q3_idx = (3 * len(gaps)) // 4
    q1 = gaps[q1_idx] if q1_idx < len(gaps) else gaps[0]
    q3 = gaps[q3_idx] if q3_idx < len(gaps) else gaps[-1]
    iqr = q3 - q1

    # For clustering, we care about the boundary between "same group" and "different group"
    # Use a tighter upper bound to exclude page transitions
    upper_bound = q3 + 1.5 * iqr if iqr > 0 else max_gap
    filtered_gaps = [g for g in gaps if g <= upper_bound]

    if not filtered_gaps:
        filtered_gaps = gaps  # Fallback to original

    # Analyze filtered gaps
    filtered_max = max(filtered_gaps)
    filtered_mean = statistics.mean(filtered_gaps)
    filtered_median = statistics.median(filtered_gaps)

    # Create histogram buckets
    num_buckets = min(20, len(filtered_gaps))
    bucket_size = (filtered_max - min_gap) / num_buckets if filtered_max > min_gap else 0.01

    histogram = defaultdict(int)
    for gap in filtered_gaps:
        bucket = int((gap - min_gap) / bucket_size) if bucket_size > 0 else 0
        histogram[bucket] += 1

    # Find natural break using largest relative jump in filtered data
    max_jump = 0
    max_jump_idx = 0
    for i in range(1, len(filtered_gaps)):
        jump = filtered_gaps[i] - filtered_gaps[i-1]
        # Use relative jump (compared to current value) to find significant breaks
        relative_jump = jump / (filtered_gaps[i-1] + 0.001)
        if jump > max_jump and relative_jump > 0.5:  # Must be at least 50% increase
            max_jump = jump
            max_jump_idx = i

    # Determine threshold
    # For clustering, we want the threshold ABOVE the "same group" gaps
    # and BELOW the "different group" gaps
    bimodal = False

    # Look for a significant jump that represents the boundary
    if max_jump > filtered_mean * 0.3 and max_jump_idx > 0:
        # Found a significant jump - use the upper value (include the gap before the jump)
        suggested = filtered_gaps[max_jump_idx - 1] * 1.5  # Add margin above the "same group" max
        bimodal = True
    else:
        # No clear separation - use percentile approach
        # We want to be ABOVE most "same group" gaps
        # For Y: checkboxes on same row have near-zero Y gaps, different rows have larger gaps
        # For X: checkboxes in same cluster have small X gaps, different clusters have larger gaps
        percentile = 0.85 if axis == "Y" else 0.70
        percentile_idx = int(len(filtered_gaps) * percentile)
        suggested = filtered_gaps[min(percentile_idx, len(filtered_gaps)-1)]

    # Apply sanity bounds based on typical document layouts
    if axis == "Y":
        # Y tolerance: checkboxes on same row typically within 1-2% of page height
        # Allow up to 3% to handle slight misalignments
        suggested = max(0.012, min(0.035, suggested))
    else:  # X
        # X gap threshold: gaps between checkbox groups typically 5-15% of page width
        # Gaps within a group (Yes/No pair) are typically < 5%
        suggested = max(0.06, min(0.15, suggested))

    # Classify gaps as "small" or "large" based on suggested threshold
    small_gaps = [g for g in gaps if g <= suggested]
    large_gaps = [g for g in gaps if g > suggested]

    return {
        "count": len(gaps),
        "filtered_count": len(filtered_gaps),
        "min": round(min_gap, 4),
        "max": round(max_gap, 4),
        "filtered_max": round(filtered_max, 4),
        "mean": round(mean_gap, 4),
        "filtered_mean": round(filtered_mean, 4),
        "median": round(median_gap, 4),
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "bimodal": bimodal,
        "suggested_threshold": round(suggested, 4),
        "small_gaps_count": len(small_gaps),
        "large_gaps_count": len(large_gaps),
        "max_jump": round(max_jump, 4),
        "histogram": {f"{min_gap + k*bucket_size:.3f}": v for k, v in sorted(histogram.items())}
    }


# =============================================================================
# CLUSTERING (with debug support)
# =============================================================================

def cluster_checkboxes(checkboxes: List[Checkbox],
                       y_tolerance: float = 0.018,
                       x_gap_threshold: float = 0.08,
                       debug: bool = False) -> Tuple[List[CheckboxCluster], List[Dict]]:
    """
    Two-stage clustering with optional debug output.

    Returns:
        - List of CheckboxCluster objects
        - List of debug events (if debug=True)
    """
    debug_events = []

    if not checkboxes:
        return [], debug_events

    clusters = []
    by_page = defaultdict(list)
    for cb in checkboxes:
        by_page[cb.page].append(cb)

    for page, page_cbs in sorted(by_page.items()):
        if debug:
            debug_events.append({
                "event": "page_start",
                "page": page,
                "checkbox_count": len(page_cbs)
            })

        # Stage 1: Group by Y
        page_cbs.sort(key=lambda c: c.bbox.y)
        y_groups = []
        current_group = []
        current_y = None

        for cb in page_cbs:
            if current_y is None:
                current_group = [cb]
                current_y = cb.bbox.y
            elif abs(cb.bbox.y - current_y) <= y_tolerance:
                current_group.append(cb)
                current_y = sum(c.bbox.y for c in current_group) / len(current_group)
                if debug:
                    debug_events.append({
                        "event": "y_merge",
                        "page": page,
                        "checkbox": cb.label,
                        "y": round(cb.bbox.y, 4),
                        "group_y": round(current_y, 4),
                        "gap": round(abs(cb.bbox.y - current_y), 4),
                        "reason": f"Y gap {abs(cb.bbox.y - current_y):.4f} <= tolerance {y_tolerance}"
                    })
            else:
                if debug:
                    debug_events.append({
                        "event": "y_split",
                        "page": page,
                        "checkbox": cb.label,
                        "y": round(cb.bbox.y, 4),
                        "prev_y": round(current_y, 4),
                        "gap": round(cb.bbox.y - current_y, 4),
                        "reason": f"Y gap {cb.bbox.y - current_y:.4f} > tolerance {y_tolerance}"
                    })
                y_groups.append(current_group)
                current_group = [cb]
                current_y = cb.bbox.y

        if current_group:
            y_groups.append(current_group)

        if debug:
            debug_events.append({
                "event": "y_groups_complete",
                "page": page,
                "num_groups": len(y_groups),
                "group_sizes": [len(g) for g in y_groups]
            })

        # Stage 2: Split each Y-group by X gaps
        for y_group in y_groups:
            x_clusters = _split_by_x_gap_debug(y_group, x_gap_threshold, debug, debug_events, page)

            for x_cluster in x_clusters:
                cluster = CheckboxCluster(page=page, checkboxes=x_cluster)
                cluster.cluster_type = _identify_cluster_type(x_cluster)
                cluster.selected_values = [c.label for c in x_cluster if c.is_selected]
                cluster.debug_info = {
                    "y_center": round(cluster.y_center, 4),
                    "x_range": [round(cluster.x_min, 4), round(cluster.x_max, 4)],
                    "labels": [c.label for c in x_cluster]
                }
                clusters.append(cluster)

    return clusters, debug_events


def _split_by_x_gap_debug(checkboxes: List[Checkbox], gap_threshold: float,
                          debug: bool, debug_events: List, page: int) -> List[List[Checkbox]]:
    """Split by X gap with debug output"""
    if len(checkboxes) <= 1:
        return [checkboxes] if checkboxes else []

    sorted_cbs = sorted(checkboxes, key=lambda c: c.bbox.x)
    groups = []
    current_group = [sorted_cbs[0]]

    for i in range(1, len(sorted_cbs)):
        prev_cb = sorted_cbs[i - 1]
        curr_cb = sorted_cbs[i]
        gap = curr_cb.bbox.x - prev_cb.bbox.right

        if gap > gap_threshold:
            if debug:
                debug_events.append({
                    "event": "x_split",
                    "page": page,
                    "prev_checkbox": prev_cb.label,
                    "curr_checkbox": curr_cb.label,
                    "gap": round(gap, 4),
                    "reason": f"X gap {gap:.4f} > threshold {gap_threshold}"
                })
            groups.append(current_group)
            current_group = [curr_cb]
        else:
            if debug and gap > 0.01:  # Only log non-trivial merges
                debug_events.append({
                    "event": "x_merge",
                    "page": page,
                    "prev_checkbox": prev_cb.label,
                    "curr_checkbox": curr_cb.label,
                    "gap": round(gap, 4),
                    "reason": f"X gap {gap:.4f} <= threshold {gap_threshold}"
                })
            current_group.append(curr_cb)

    if current_group:
        groups.append(current_group)

    return groups


def _identify_cluster_type(checkboxes: List[Checkbox]) -> str:
    labels = {c.label.lower().strip() for c in checkboxes}

    if len(checkboxes) == 1:
        return "single"

    if labels == {'yes', 'no'} or labels <= {'yes', 'no', ''}:
        return "yes_no"

    if labels <= {'m', 'f', 'x', 'male', 'female', ''}:
        return "gender"

    if len(checkboxes) == 2:
        return "binary"

    return "multi_select"


# =============================================================================
# QUESTION ASSOCIATION
# =============================================================================

def associate_questions(clusters: List[CheckboxCluster],
                        text_lines: List[TextLine],
                        y_tolerance: float = 0.025,
                        x_search_distance: float = 0.4,
                        debug: bool = False) -> List[Dict]:
    """
    Associate prompts/labels with checkbox clusters.

    Simple proximity-based logic:
    1. Find text on same row (within y_tolerance), to the left of checkboxes
    2. Pick the one with best vertical alignment (closest Y center)
    3. X distance used as tiebreaker
    """
    debug_events = []
    checkbox_labels = {'yes', 'no', 'm', 'f', 'x', 'male', 'female', ''}

    for cluster in clusters:
        page_lines = [l for l in text_lines if l.page == cluster.page]
        prompt = None
        candidates = []

        # Find text on same row, to the left of checkboxes
        for line in page_lines:
            # Check if on same row (within Y tolerance)
            if abs(line.bbox.center_y - cluster.y_center) < y_tolerance:
                text = line.text.strip()
                # Skip checkbox labels and very short text
                if text.lower() not in checkbox_labels and len(text) > 2:
                    score = _score_prompt_candidate(line, cluster, x_search_distance)
                    if score is not None:
                        candidates.append({
                            'line': line,
                            'text': text,
                            'score': score,
                            'y_dist': abs(line.bbox.center_y - cluster.y_center),
                            'x_dist': cluster.x_min - line.bbox.right
                        })

        # Pick the best candidate (lowest score = best vertical alignment)
        if candidates:
            candidates.sort(key=lambda c: c['score'])
            best = candidates[0]
            prompt = _clean_question_text(best['text'])

        cluster.question = prompt

        if debug:
            debug_events.append({
                "event": "prompt_found" if prompt else "prompt_not_found",
                "page": cluster.page,
                "cluster_y": round(cluster.y_center, 4),
                "cluster_x_min": round(cluster.x_min, 4),
                "cluster_labels": [c.label for c in cluster.checkboxes],
                "prompt": prompt,
                "num_candidates": len(candidates),
                "top_candidates": [
                    {"text": c['text'][:50], "score": round(c['score'], 3),
                     "y_dist": round(c['y_dist'], 4), "x_dist": round(c['x_dist'], 4)}
                    for c in candidates[:3]
                ]
            })

    return debug_events


def _score_prompt_candidate(line: TextLine, cluster: CheckboxCluster,
                            max_x_distance: float = 0.4) -> float:
    """
    Score a text line as a potential prompt for a checkbox cluster.

    Simple proximity-based scoring:
    - Primary: Vertical alignment (closer Y = higher score)
    - Constraint: Must be to the left and within acceptable X range

    Returns negative score (lower = better) for sorting, or None if invalid.
    """
    # Calculate vertical distance (Y alignment)
    y_distance = abs(line.bbox.center_y - cluster.y_center)

    # Calculate horizontal distance (must be to the left)
    x_distance = cluster.x_min - line.bbox.right

    # Reject if too far horizontally
    if x_distance > max_x_distance:
        return None

    # Reject if text is to the right of checkboxes
    if x_distance < -0.02:  # Small tolerance for overlap
        return None

    # Score: prioritize vertical alignment, use X as tiebreaker
    # Lower score = better (for sorting)
    # Y alignment is primary (weighted more heavily)
    # X distance is secondary tiebreaker
    score = (y_distance * 100) + (x_distance * 10)

    return score


def _clean_question_text(text: str) -> str:
    text = text.rstrip(':').strip()
    for label in ['Yes', 'No', 'M', 'F', 'X', 'Yes No', 'No Yes']:
        if text.endswith(' ' + label):
            text = text[:-len(label) - 1]
    return text.strip()


# =============================================================================
# VISUALIZATION
# =============================================================================

def visualize_page(checkboxes: List[Checkbox],
                   text_lines: List[TextLine],
                   clusters: List[CheckboxCluster],
                   page: int,
                   width: int = 100,
                   height: int = 50) -> str:
    """
    Create ASCII visualization of a page showing checkboxes and clusters.

    Legend:
    - [X] = Selected checkbox
    - [ ] = Unselected checkbox
    - ### = Cluster boundary
    - ... = Text line
    """
    # Create grid
    grid = [[' ' for _ in range(width)] for _ in range(height)]

    page_cbs = [c for c in checkboxes if c.page == page]
    page_clusters = [c for c in clusters if c.page == page]
    page_lines = [l for l in text_lines if l.page == page]

    # Draw cluster boundaries
    for i, cluster in enumerate(page_clusters):
        x1 = int(cluster.x_min * (width - 1))
        x2 = int(cluster.x_max * (width - 1))
        y = int(cluster.y_center * (height - 1))

        # Draw horizontal line for cluster
        for x in range(max(0, x1-1), min(width, x2+2)):
            if 0 <= y < height:
                if grid[y][x] == ' ':
                    grid[y][x] = '─'

    # Draw checkboxes
    for cb in page_cbs:
        x = int(cb.bbox.center_x * (width - 1))
        y = int(cb.bbox.center_y * (height - 1))

        if 0 <= x < width and 0 <= y < height:
            symbol = '■' if cb.is_selected else '□'
            grid[y][x] = symbol

    # Draw some text indicators (just markers, not full text)
    for line in page_lines[:30]:  # Limit to avoid clutter
        x = int(line.bbox.x * (width - 1))
        y = int(line.bbox.center_y * (height - 1))

        if 0 <= x < width and 0 <= y < height:
            if grid[y][x] == ' ':
                grid[y][x] = '·'

    # Build output
    output = []
    output.append(f"Page {page} Visualization ({width}x{height})")
    output.append("=" * width)
    output.append(f"Legend: ■=Selected □=Unselected ─=Cluster ·=Text")
    output.append("-" * width)

    # Add Y-axis labels
    for y, row in enumerate(grid):
        y_coord = y / (height - 1)
        if y % 5 == 0:
            label = f"{y_coord:.2f}|"
        else:
            label = "    |"
        output.append(label + ''.join(row))

    output.append("-" * width)

    # Add X-axis labels
    x_labels = "    |" + "".join(
        f"{(i/(width-1)):.1f}"[1] if i % 10 == 0 else " "
        for i in range(width)
    )
    output.append(x_labels)

    return '\n'.join(output)


def generate_debug_report(checkboxes: List[Checkbox],
                          text_lines: List[TextLine],
                          clusters: List[CheckboxCluster],
                          auto_tune: AutoTuneResult,
                          cluster_debug: List[Dict],
                          question_debug: List[Dict]) -> str:
    """Generate comprehensive debug report"""
    lines = []

    lines.append("=" * 80)
    lines.append("CHECKBOX PROCESSOR DEBUG REPORT")
    lines.append("=" * 80)

    # Auto-tune results
    lines.append("\n## AUTO-TUNE ANALYSIS")
    lines.append("-" * 40)
    lines.append(f"Confidence: {auto_tune.confidence.upper()}")
    lines.append(f"Suggested Y tolerance: {auto_tune.suggested_y_tolerance}")
    lines.append(f"Suggested X gap threshold: {auto_tune.suggested_x_gap_threshold}")

    if auto_tune.notes:
        lines.append("\nNotes:")
        for note in auto_tune.notes:
            lines.append(f"  - {note}")

    lines.append("\nY-Gap Analysis:")
    y = auto_tune.y_gap_analysis
    if y:
        lines.append(f"  Count: {y.get('count', 0)}")
        lines.append(f"  Range: [{y.get('min', 0):.4f}, {y.get('max', 0):.4f}]")
        lines.append(f"  Mean: {y.get('mean', 0):.4f}, Median: {y.get('median', 0):.4f}")
        lines.append(f"  Bimodal: {y.get('bimodal', False)}")
        lines.append(f"  Small gaps: {y.get('small_gaps_count', 0)}, Large gaps: {y.get('large_gaps_count', 0)}")

    lines.append("\nX-Gap Analysis:")
    x = auto_tune.x_gap_analysis
    if x:
        lines.append(f"  Count: {x.get('count', 0)}")
        lines.append(f"  Range: [{x.get('min', 0):.4f}, {x.get('max', 0):.4f}]")
        lines.append(f"  Mean: {x.get('mean', 0):.4f}, Median: {x.get('median', 0):.4f}")
        lines.append(f"  Bimodal: {x.get('bimodal', False)}")
        lines.append(f"  Small gaps: {x.get('small_gaps_count', 0)}, Large gaps: {x.get('large_gaps_count', 0)}")

    # Clustering decisions
    lines.append("\n\n## CLUSTERING DECISIONS")
    lines.append("-" * 40)

    splits = [e for e in cluster_debug if e.get('event') in ('y_split', 'x_split')]
    lines.append(f"\nTotal split decisions: {len(splits)}")

    for event in splits[:20]:  # Limit output
        lines.append(f"\n  [{event['event'].upper()}] Page {event['page']}")
        lines.append(f"    {event.get('reason', '')}")
        if 'prev_checkbox' in event:
            lines.append(f"    Between: '{event.get('prev_checkbox', '')}' and '{event.get('curr_checkbox', '')}'")

    # Cluster summary
    lines.append("\n\n## CLUSTER SUMMARY")
    lines.append("-" * 40)

    for cluster in clusters:
        labels = [c.label[:15] for c in cluster.checkboxes]
        selected = [c.label for c in cluster.checkboxes if c.is_selected]
        lines.append(f"\nPage {cluster.page} | Y={cluster.y_center:.3f} | Type: {cluster.cluster_type}")
        lines.append(f"  Labels: {labels}")
        lines.append(f"  Selected: {selected if selected else 'None'}")
        lines.append(f"  Question: {cluster.question[:60] if cluster.question else 'NOT FOUND'}...")

    # Page visualizations
    lines.append("\n\n## PAGE VISUALIZATIONS")
    lines.append("-" * 40)

    pages = sorted(set(c.page for c in checkboxes))
    for page in pages:
        lines.append("\n" + visualize_page(checkboxes, text_lines, clusters, page))

    return '\n'.join(lines)


# =============================================================================
# MAIN PROCESSING
# =============================================================================

def process_document(data: dict,
                     y_tolerance: float = None,
                     x_gap_threshold: float = None,
                     auto_tune: bool = True,
                     debug: bool = False) -> dict:
    """
    Main processing function with auto-tuning and debug support.

    Args:
        data: Textract response
        y_tolerance: Override Y tolerance (None = auto-tune)
        x_gap_threshold: Override X gap threshold (None = auto-tune)
        auto_tune: Whether to run auto-tuning analysis
        debug: Whether to generate debug output
    """
    # Extract
    checkboxes, text_lines = extract_data(data)

    # Auto-tune
    tune_result = None
    if auto_tune:
        tune_result = auto_tune_parameters(checkboxes, debug=debug)

        if y_tolerance is None:
            y_tolerance = tune_result.suggested_y_tolerance
        if x_gap_threshold is None:
            x_gap_threshold = tune_result.suggested_x_gap_threshold
    else:
        y_tolerance = y_tolerance or 0.018
        x_gap_threshold = x_gap_threshold or 0.08

    # Cluster
    clusters, cluster_debug = cluster_checkboxes(
        checkboxes, y_tolerance, x_gap_threshold, debug=debug
    )

    # Associate questions
    question_debug = associate_questions(clusters, text_lines, debug=debug)

    # Build result
    result = {
        "config": {
            "y_tolerance": y_tolerance,
            "x_gap_threshold": x_gap_threshold,
            "auto_tuned": auto_tune
        },
        "summary": {
            "total_checkboxes": len(checkboxes),
            "total_clusters": len(clusters),
            "clusters_with_questions": sum(1 for c in clusters if c.question),
            "clusters_with_selections": sum(1 for c in clusters if c.selected_values),
            "cluster_types": defaultdict(int)
        },
        "clusters": [],
        "field_mappings": {}
    }

    if tune_result:
        result["auto_tune"] = {
            "confidence": tune_result.confidence,
            "suggested_y_tolerance": tune_result.suggested_y_tolerance,
            "suggested_x_gap_threshold": tune_result.suggested_x_gap_threshold,
            "y_gap_analysis": tune_result.y_gap_analysis,
            "x_gap_analysis": tune_result.x_gap_analysis,
            "notes": tune_result.notes
        }

    for cluster in clusters:
        result["summary"]["cluster_types"][cluster.cluster_type] += 1

        cluster_data = {
            "page": cluster.page,
            "y_position": round(cluster.y_center, 4),
            "x_range": [round(cluster.x_min, 4), round(cluster.x_max, 4)],
            "type": cluster.cluster_type,
            "question": cluster.question,
            "options": [
                {"label": c.label, "selected": c.is_selected, "x": round(c.bbox.x, 4)}
                for c in sorted(cluster.checkboxes, key=lambda x: x.bbox.x)
            ],
            "selected_values": cluster.selected_values
        }
        result["clusters"].append(cluster_data)

        if cluster.question and cluster.selected_values:
            key = cluster.question
            value = cluster.selected_values[0] if len(cluster.selected_values) == 1 else cluster.selected_values
            result["field_mappings"][key] = value

    result["summary"]["cluster_types"] = dict(result["summary"]["cluster_types"])

    # Debug report
    if debug and tune_result:
        result["debug_report"] = generate_debug_report(
            checkboxes, text_lines, clusters, tune_result, cluster_debug, question_debug
        )

    return result


def main():
    import sys

    # Parse arguments
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    flags = [a for a in sys.argv[1:] if a.startswith('--')]

    input_file = args[0] if len(args) > 0 else 'SURGERYTEST/analyzeDocResponse.json'
    output_file = args[1] if len(args) > 1 else 'checkbox_fields_v3.json'
    debug_mode = '--debug' in flags

    print(f"Loading {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"Processing (debug={debug_mode})...")
    result = process_document(data, debug=debug_mode)

    # Print summary
    print(f"\n{'='*70}")
    print("AUTO-TUNE RESULTS")
    print(f"{'='*70}")
    if "auto_tune" in result:
        at = result["auto_tune"]
        print(f"  Confidence: {at['confidence']}")
        print(f"  Suggested Y tolerance: {at['suggested_y_tolerance']}")
        print(f"  Suggested X gap threshold: {at['suggested_x_gap_threshold']}")
        if at['notes']:
            print(f"  Notes: {at['notes']}")

    print(f"\n{'='*70}")
    print("PROCESSING SUMMARY")
    print(f"{'='*70}")
    print(f"  Total checkboxes: {result['summary']['total_checkboxes']}")
    print(f"  Total clusters: {result['summary']['total_clusters']}")
    print(f"  With questions: {result['summary']['clusters_with_questions']}")
    print(f"  With selections: {result['summary']['clusters_with_selections']}")
    print(f"  Cluster types: {result['summary']['cluster_types']}")

    print(f"\n{'='*70}")
    print("FIELD MAPPINGS")
    print(f"{'='*70}")
    for q, a in result['field_mappings'].items():
        q_short = q[:55] + "..." if len(q) > 55 else q
        print(f"\n  Q: {q_short}")
        print(f"  A: {a}")

    # Save
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\n\nResults saved to {output_file}")

    # Save debug report separately if in debug mode
    if debug_mode and "debug_report" in result:
        debug_file = output_file.replace('.json', '_debug.txt')
        with open(debug_file, 'w', encoding='utf-8') as f:
            f.write(result["debug_report"])
        print(f"Debug report saved to {debug_file}")


if __name__ == '__main__':
    main()
