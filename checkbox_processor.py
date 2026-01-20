"""
Checkbox Field Processor for AWS Textract analyzeDocResponse.json

Algorithm Overview:
1. Extract simplified block data from analyzeDocResponse.json
2. Cluster checkboxes by Y-coordinate (same row = same question group)
3. Associate each cluster with its question text using spatial proximity
4. Output structured checkbox_fields.json with question -> selection mapping
"""

import json
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple


@dataclass
class Checkbox:
    """Represents a checkbox element"""
    id: str
    page: int
    label: str  # "Yes", "No", "M", "F", "X", etc.
    x: float
    y: float
    width: float
    height: float
    status: str  # "SELECTED" or "NOT_SELECTED"


@dataclass
class TextLine:
    """Represents a line of text"""
    id: str
    page: int
    text: str
    x: float
    y: float
    width: float
    height: float
    confidence: float


@dataclass
class CheckboxGroup:
    """A group of related checkboxes (e.g., Yes/No pair or M/F/X options)"""
    page: int
    y_center: float
    checkboxes: List[Checkbox]
    question_text: Optional[str] = None
    selected_value: Optional[str] = None


def load_textract_response(filepath: str) -> dict:
    """Load the Textract response JSON"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_simplified_data(data: dict) -> Tuple[List[Checkbox], List[TextLine], dict]:
    """
    Extract simplified checkbox and text data from Textract response.

    Returns:
        - List of Checkbox objects
        - List of TextLine objects
        - Block ID lookup dict
    """
    blocks_by_id = {b['Id']: b for b in data['Blocks']}
    checkboxes = []
    text_lines = []

    # Extract checkboxes via KEY_VALUE_SET relationships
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
                                    # Get the label text
                                    label = _get_key_text(key_block, blocks_by_id)
                                    bbox = child['Geometry']['BoundingBox']

                                    checkboxes.append(Checkbox(
                                        id=child['Id'],
                                        page=page,
                                        label=label,
                                        x=bbox['Left'],
                                        y=bbox['Top'],
                                        width=bbox['Width'],
                                        height=bbox['Height'],
                                        status=child['SelectionStatus']
                                    ))

    # Extract text lines
    for block in data['Blocks']:
        if block['BlockType'] == 'LINE':
            bbox = block['Geometry']['BoundingBox']
            text_lines.append(TextLine(
                id=block['Id'],
                page=block.get('Page', 1),
                text=block.get('Text', ''),
                x=bbox['Left'],
                y=bbox['Top'],
                width=bbox['Width'],
                height=bbox['Height'],
                confidence=block.get('Confidence', 0)
            ))

    return checkboxes, text_lines, blocks_by_id


def _get_key_text(key_block: dict, blocks_by_id: dict) -> str:
    """Extract the text content of a KEY block"""
    text_parts = []
    for rel in key_block.get('Relationships', []):
        if rel['Type'] == 'CHILD':
            for child_id in rel['Ids']:
                word = blocks_by_id.get(child_id)
                if word and word['BlockType'] == 'WORD':
                    text_parts.append(word.get('Text', ''))
    return ' '.join(text_parts).strip()


def cluster_checkboxes_by_row(checkboxes: List[Checkbox], y_tolerance: float = 0.015) -> List[CheckboxGroup]:
    """
    Cluster checkboxes that are on the same horizontal row.

    Args:
        checkboxes: List of checkbox objects
        y_tolerance: Maximum Y difference to consider same row

    Returns:
        List of CheckboxGroup objects
    """
    if not checkboxes:
        return []

    # Sort by page, then Y position
    sorted_cbs = sorted(checkboxes, key=lambda c: (c.page, c.y))

    groups = []
    current_group = []
    current_page = None
    current_y = None

    for cb in sorted_cbs:
        # Start new group if different page or Y position too far
        if (current_page is not None and cb.page != current_page) or \
           (current_y is not None and abs(cb.y - current_y) > y_tolerance):
            if current_group:
                avg_y = sum(c.y for c in current_group) / len(current_group)
                groups.append(CheckboxGroup(
                    page=current_page,
                    y_center=avg_y,
                    checkboxes=current_group.copy()
                ))
            current_group = []

        current_group.append(cb)
        current_page = cb.page
        current_y = cb.y if current_y is None else (current_y + cb.y) / 2

    # Don't forget last group
    if current_group:
        avg_y = sum(c.y for c in current_group) / len(current_group)
        groups.append(CheckboxGroup(
            page=current_page,
            y_center=avg_y,
            checkboxes=current_group
        ))

    return groups


def find_question_for_group(group: CheckboxGroup, text_lines: List[TextLine],
                            y_tolerance: float = 0.025, lookback_lines: int = 2) -> Optional[str]:
    """
    Find the question text associated with a checkbox group.

    Strategy:
    1. Look for text on the same Y row, to the LEFT of checkboxes
    2. Select the CLOSEST text segment to the checkboxes (not all text on the row)
    3. If no good match, look at lines slightly ABOVE the checkboxes

    Args:
        group: CheckboxGroup to find question for
        text_lines: All text lines from the document
        y_tolerance: Y distance tolerance for "same row"
        lookback_lines: How many lines above to search

    Returns:
        Question text or None
    """
    page_lines = [l for l in text_lines if l.page == group.page]
    min_checkbox_x = min(c.x for c in group.checkboxes)

    # Labels to filter out
    checkbox_labels = {'yes', 'no', 'm', 'f', 'x', 'male', 'female'}

    # Strategy 1: Find text on same row, to the left of checkboxes
    same_row_lines = []
    for line in page_lines:
        line_center_y = line.y + line.height / 2
        group_center_y = group.y_center

        # Same row check (tighter tolerance)
        if abs(line_center_y - group_center_y) < y_tolerance:
            line_right_edge = line.x + line.width
            # Must be to the left of checkboxes
            if line_right_edge < min_checkbox_x + 0.02:
                # Filter out pure checkbox labels
                clean_text = line.text.strip()
                if clean_text.lower() not in checkbox_labels and len(clean_text) > 2:
                    same_row_lines.append(line)

    if same_row_lines:
        # Sort by X position descending - prefer CLOSEST to checkboxes (rightmost)
        same_row_lines.sort(key=lambda l: -(l.x + l.width))

        # Take the closest substantial text segment
        for line in same_row_lines:
            text = line.text.strip()
            # Skip very short text or numbers only
            if len(text) > 5 or '?' in text or ':' in text:
                # Clean up: remove trailing Yes/No/checkbox labels
                for label in ['Yes', 'No', 'M', 'F', 'X', 'Yes No', 'No Yes']:
                    if text.endswith(' ' + label):
                        text = text[:-len(label)-1]
                    if text.endswith(label + ' '):
                        text = text[:-len(label)-1]
                return text.strip().rstrip(':').strip() + '?'

    # Strategy 2: Look at lines above
    lines_above = []
    for line in page_lines:
        # Line must be above the checkbox group
        if line.y < group.y_center - 0.005:
            # And within reasonable distance
            if group.y_center - line.y < 0.04:
                lines_above.append(line)

    if lines_above:
        # Sort by Y descending (closest to checkboxes first)
        lines_above.sort(key=lambda l: -l.y)
        # Take the closest line that looks like a question
        for line in lines_above[:lookback_lines]:
            text = line.text.strip()
            if len(text) > 10 and text.lower() not in checkbox_labels:
                # Check if it contains question indicators
                if '?' in text or ':' in text or text[0].isdigit():
                    return text.rstrip(':').strip()

    # Strategy 3: Just take the closest text to the left
    if same_row_lines:
        return same_row_lines[0].text.strip()

    return None


def determine_selected_value(group: CheckboxGroup) -> Optional[str]:
    """Determine which value is selected in a checkbox group"""
    selected = [c for c in group.checkboxes if c.status == 'SELECTED']
    if len(selected) == 1:
        return selected[0].label
    elif len(selected) > 1:
        # Multiple selections - return all
        return ', '.join(c.label for c in selected)
    return None


def process_checkboxes(data: dict) -> Dict:
    """
    Main processing function.

    Returns a structured dict with:
    - simplified_blocks: Simplified checkbox and line data
    - checkbox_groups: Clustered checkboxes with questions
    - field_mappings: Final question -> answer mappings
    """
    # Step 1: Extract simplified data
    checkboxes, text_lines, _ = extract_simplified_data(data)

    # Step 2: Cluster checkboxes by row
    groups = cluster_checkboxes_by_row(checkboxes)

    # Step 3: Find questions for each group
    for group in groups:
        group.question_text = find_question_for_group(group, text_lines)
        group.selected_value = determine_selected_value(group)

    # Step 4: Build output structure
    simplified_blocks = {
        'checkboxes': [
            {
                'id': c.id,
                'page': c.page,
                'label': c.label,
                'position': {'x': c.x, 'y': c.y, 'width': c.width, 'height': c.height},
                'status': c.status
            }
            for c in checkboxes
        ],
        'text_lines': [
            {
                'id': l.id,
                'page': l.page,
                'text': l.text,
                'position': {'x': l.x, 'y': l.y, 'width': l.width, 'height': l.height},
                'confidence': l.confidence
            }
            for l in text_lines
        ]
    }

    checkbox_groups = [
        {
            'page': g.page,
            'y_center': g.y_center,
            'question': g.question_text,
            'options': [{'label': c.label, 'selected': c.status == 'SELECTED'} for c in g.checkboxes],
            'selected_value': g.selected_value
        }
        for g in groups
    ]

    # Build field mappings (question -> answer)
    field_mappings = {}
    for g in groups:
        if g.question_text and g.selected_value:
            # Clean up question text for use as key
            key = g.question_text
            # Remove leading numbers and punctuation
            if key and key[0].isdigit():
                parts = key.split('.', 1)
                if len(parts) > 1:
                    key = parts[1].strip()
            field_mappings[key] = g.selected_value

    return {
        'summary': {
            'total_checkboxes': len(checkboxes),
            'total_groups': len(groups),
            'groups_with_questions': sum(1 for g in groups if g.question_text),
            'groups_with_selections': sum(1 for g in groups if g.selected_value)
        },
        'simplified_blocks': simplified_blocks,
        'checkbox_groups': checkbox_groups,
        'field_mappings': field_mappings
    }


def main():
    import sys

    input_file = sys.argv[1] if len(sys.argv) > 1 else 'SURGERYTEST/analyzeDocResponse.json'
    output_file = sys.argv[2] if len(sys.argv) > 2 else 'checkbox_fields.json'

    print(f"Loading {input_file}...")
    data = load_textract_response(input_file)

    print("Processing checkboxes...")
    result = process_checkboxes(data)

    print(f"\nSummary:")
    print(f"  Total checkboxes: {result['summary']['total_checkboxes']}")
    print(f"  Checkbox groups: {result['summary']['total_groups']}")
    print(f"  Groups with questions: {result['summary']['groups_with_questions']}")
    print(f"  Groups with selections: {result['summary']['groups_with_selections']}")

    print(f"\nField Mappings Found:")
    print("=" * 60)
    for question, answer in result['field_mappings'].items():
        q_preview = question[:50] + "..." if len(question) > 50 else question
        print(f"  {q_preview}")
        print(f"    -> {answer}")
        print()

    # Save output
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)

    print(f"\nResults saved to {output_file}")


if __name__ == '__main__':
    main()
