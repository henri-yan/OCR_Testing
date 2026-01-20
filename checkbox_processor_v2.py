"""
Checkbox Field Processor v2 - Improved Clustering

Key improvements over v1:
1. Two-stage clustering: Y-axis (same row) then X-axis (gap detection)
2. Pattern recognition to identify checkbox types
3. Better question association using spatial relationships
4. Generalizable to different document types
"""

import json
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from collections import defaultdict


@dataclass
class BoundingBox:
    """Normalized bounding box (0-1 coordinates)"""
    x: float      # Left edge
    y: float      # Top edge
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
    status: str  # "SELECTED" or "NOT_SELECTED"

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
    cluster_type: str = "unknown"  # "yes_no", "multi_select", "single", "radio"
    question: Optional[str] = None
    selected_values: List[str] = field(default_factory=list)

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

    # Extract checkboxes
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

    # Extract text lines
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
    """Extract text from a KEY block"""
    words = []
    for rel in key_block.get('Relationships', []):
        if rel['Type'] == 'CHILD':
            for child_id in rel['Ids']:
                word = blocks_by_id.get(child_id)
                if word and word['BlockType'] == 'WORD':
                    words.append(word.get('Text', ''))
    return ' '.join(words).strip()


# =============================================================================
# CLUSTERING
# =============================================================================

def cluster_checkboxes(checkboxes: List[Checkbox],
                       y_tolerance: float = 0.018,
                       x_gap_threshold: float = 0.08) -> List[CheckboxCluster]:
    """
    Two-stage clustering algorithm:

    Stage 1: Group by Y-coordinate (same horizontal row)
    Stage 2: Sub-group by X-coordinate gaps (separate questions on same row)

    Args:
        checkboxes: List of checkbox objects
        y_tolerance: Max Y difference to consider "same row" (default ~1.8% of page)
        x_gap_threshold: Min X gap to split into separate clusters (default ~8% of page)

    Returns:
        List of CheckboxCluster objects
    """
    if not checkboxes:
        return []

    clusters = []

    # Group by page first
    by_page = defaultdict(list)
    for cb in checkboxes:
        by_page[cb.page].append(cb)

    for page, page_cbs in by_page.items():
        # Stage 1: Group by Y (same row)
        page_cbs.sort(key=lambda c: c.bbox.y)
        y_groups = []
        current_group = []
        current_y = None

        for cb in page_cbs:
            if current_y is None or abs(cb.bbox.y - current_y) <= y_tolerance:
                current_group.append(cb)
                # Update running average Y
                current_y = sum(c.bbox.y for c in current_group) / len(current_group)
            else:
                if current_group:
                    y_groups.append(current_group)
                current_group = [cb]
                current_y = cb.bbox.y

        if current_group:
            y_groups.append(current_group)

        # Stage 2: Split each Y-group by X gaps
        for y_group in y_groups:
            x_clusters = _split_by_x_gap(y_group, x_gap_threshold)
            for x_cluster in x_clusters:
                cluster = CheckboxCluster(page=page, checkboxes=x_cluster)
                cluster.cluster_type = _identify_cluster_type(x_cluster)
                cluster.selected_values = [c.label for c in x_cluster if c.is_selected]
                clusters.append(cluster)

    return clusters


def _split_by_x_gap(checkboxes: List[Checkbox], gap_threshold: float) -> List[List[Checkbox]]:
    """
    Split a row of checkboxes into sub-groups based on X-coordinate gaps.

    Example: [Yes][No]    [Yes][No]    [Yes][No]
             ^-------^    ^-------^    ^-------^
             Group 1      Group 2      Group 3
                     ^^^^        ^^^^
                     gaps > threshold
    """
    if len(checkboxes) <= 1:
        return [checkboxes] if checkboxes else []

    # Sort by X position
    sorted_cbs = sorted(checkboxes, key=lambda c: c.bbox.x)

    groups = []
    current_group = [sorted_cbs[0]]

    for i in range(1, len(sorted_cbs)):
        prev_cb = sorted_cbs[i - 1]
        curr_cb = sorted_cbs[i]

        # Calculate gap between previous checkbox's right edge and current's left edge
        gap = curr_cb.bbox.x - prev_cb.bbox.right

        if gap > gap_threshold:
            # Large gap - start new group
            groups.append(current_group)
            current_group = [curr_cb]
        else:
            # Small gap - same group
            current_group.append(curr_cb)

    if current_group:
        groups.append(current_group)

    return groups


def _identify_cluster_type(checkboxes: List[Checkbox]) -> str:
    """
    Identify the type of checkbox cluster based on labels.

    Types:
    - "yes_no": Two options labeled Yes/No
    - "gender": M/F/X options
    - "multi_select": Multiple options (radio buttons)
    - "single": Single checkbox (toggle/acknowledgment)
    """
    labels = {c.label.lower().strip() for c in checkboxes}

    if len(checkboxes) == 1:
        return "single"

    if labels == {'yes', 'no'} or labels == {'yes', ''} or labels == {'no', ''}:
        return "yes_no"

    if labels <= {'m', 'f', 'x', 'male', 'female'}:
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
                        x_search_distance: float = 0.5) -> None:
    """
    Associate each cluster with its question text.

    Strategy:
    1. Find text on same row, to the LEFT of checkboxes
    2. Take the CLOSEST text segment (not all text on row)
    3. If no good match, look at line above
    4. Filter out checkbox labels from question text
    """
    checkbox_labels = {'yes', 'no', 'm', 'f', 'x', 'male', 'female', ''}

    for cluster in clusters:
        page_lines = [l for l in text_lines if l.page == cluster.page]
        question = None

        # Strategy 1: Same row, to the left
        same_row = []
        for line in page_lines:
            # Check if on same row
            if abs(line.bbox.center_y - cluster.y_center) < y_tolerance:
                # Check if to the left of cluster
                if line.bbox.right < cluster.x_min + 0.02:
                    # Check if within search distance
                    if cluster.x_min - line.bbox.right < x_search_distance:
                        if line.text.lower().strip() not in checkbox_labels:
                            same_row.append(line)

        if same_row:
            # Sort by X descending (closest to checkboxes first)
            same_row.sort(key=lambda l: -l.bbox.right)
            # Take the closest substantial text
            for line in same_row:
                text = line.text.strip()
                if len(text) > 3 and text.lower() not in checkbox_labels:
                    question = _clean_question_text(text)
                    break

        # Strategy 2: Line above
        if not question:
            lines_above = []
            for line in page_lines:
                # Must be above cluster
                if line.bbox.bottom < cluster.y_center:
                    # And within reasonable distance
                    if cluster.y_center - line.bbox.bottom < 0.04:
                        # And horizontally overlapping or nearby
                        if (line.bbox.x < cluster.x_max + 0.1 and
                            line.bbox.right > cluster.x_min - 0.1):
                            if line.text.lower().strip() not in checkbox_labels:
                                lines_above.append(line)

            if lines_above:
                # Sort by Y descending (closest first)
                lines_above.sort(key=lambda l: -l.bbox.y)
                for line in lines_above:
                    text = line.text.strip()
                    if len(text) > 10:
                        question = _clean_question_text(text)
                        break

        cluster.question = question


def _clean_question_text(text: str) -> str:
    """Clean up question text"""
    # Remove trailing colons and whitespace
    text = text.rstrip(':').strip()
    # Remove trailing checkbox labels
    for label in ['Yes', 'No', 'M', 'F', 'X', 'Yes No', 'No Yes']:
        if text.endswith(' ' + label):
            text = text[:-len(label) - 1]
    return text.strip()


# =============================================================================
# MAIN PROCESSING
# =============================================================================

def process_document(data: dict,
                     y_tolerance: float = 0.018,
                     x_gap_threshold: float = 0.08) -> dict:
    """
    Main processing function.

    Args:
        data: Textract analyzeDocResponse.json content
        y_tolerance: Y clustering tolerance (adjust for different doc layouts)
        x_gap_threshold: X gap to split clusters (adjust for different doc layouts)

    Returns:
        Structured result dict
    """
    # Extract
    checkboxes, text_lines = extract_data(data)

    # Cluster
    clusters = cluster_checkboxes(checkboxes, y_tolerance, x_gap_threshold)

    # Associate questions
    associate_questions(clusters, text_lines)

    # Build output
    result = {
        "config": {
            "y_tolerance": y_tolerance,
            "x_gap_threshold": x_gap_threshold
        },
        "summary": {
            "total_checkboxes": len(checkboxes),
            "total_clusters": len(clusters),
            "clusters_with_questions": sum(1 for c in clusters if c.question),
            "clusters_with_selections": sum(1 for c in clusters if c.selected_values),
            "cluster_types": {}
        },
        "clusters": [],
        "field_mappings": {}
    }

    # Count cluster types
    for cluster in clusters:
        ct = cluster.cluster_type
        result["summary"]["cluster_types"][ct] = result["summary"]["cluster_types"].get(ct, 0) + 1

    # Build cluster details
    for cluster in clusters:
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

        # Build field mapping
        if cluster.question and cluster.selected_values:
            key = cluster.question
            value = cluster.selected_values[0] if len(cluster.selected_values) == 1 else cluster.selected_values
            result["field_mappings"][key] = value

    return result


def main():
    import sys

    input_file = sys.argv[1] if len(sys.argv) > 1 else 'SURGERYTEST/analyzeDocResponse.json'
    output_file = sys.argv[2] if len(sys.argv) > 2 else 'checkbox_fields_v2.json'

    print(f"Loading {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print("Processing with v2 algorithm...")
    result = process_document(data)

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"  Total checkboxes:        {result['summary']['total_checkboxes']}")
    print(f"  Total clusters:          {result['summary']['total_clusters']}")
    print(f"  With questions:          {result['summary']['clusters_with_questions']}")
    print(f"  With selections:         {result['summary']['clusters_with_selections']}")
    print(f"\n  Cluster types:")
    for ct, count in result['summary']['cluster_types'].items():
        print(f"    {ct}: {count}")

    print(f"\n{'='*60}")
    print("FIELD MAPPINGS")
    print(f"{'='*60}")
    for question, answer in result['field_mappings'].items():
        q = question[:55] + "..." if len(question) > 55 else question
        print(f"\n  Q: {q}")
        print(f"  A: {answer}")

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)

    print(f"\n\nResults saved to {output_file}")


if __name__ == '__main__':
    main()
