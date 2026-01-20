"""
Checkbox Validator - Cross-validates spatial clustering against rawText.txt

Uses the sequential text flow from rawText.txt to:
1. Extract expected question -> checkbox option mappings
2. Compare against spatial clustering results
3. Flag discrepancies and potential errors
"""

import re
import json
from typing import List, Dict, Tuple, Optional
from difflib import SequenceMatcher


def parse_raw_text(filepath: str) -> List[Dict]:
    """
    Parse rawText.txt to extract question -> checkbox option patterns.

    Looks for patterns like:
    - "Question text?" followed by "Yes" / "No"
    - "1. Question text" followed by checkbox options
    - Checkbox options: Yes, No, M, F, X, SELECTED, NOT_SELECTED, etc.
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # Clean lines: remove line numbers and arrows from rawText format
    cleaned_lines = []
    for line in lines:
        # rawText format: "   123→text here"
        match = re.match(r'^\s*\d+→(.*)$', line)
        if match:
            cleaned_lines.append(match.group(1))
        else:
            cleaned_lines.append(line.rstrip())

    # Identify checkbox option keywords
    checkbox_options = {'yes', 'no', 'm', 'f', 'x', 'selected', 'not_selected',
                        'male', 'female', 'none', 'both'}

    # Also match compound options like "Paper Check", "Direct Deposit", etc.
    compound_options = {
        'paper check', 'direct deposit', 'checking account', 'savings account',
        'employee', 'proprietor', 'partner', 'owner', 'co-owner', 'spouse of employer',
        'nys disability', 'pfl', 'both disability and pfl'
    }

    questions = []
    i = 0

    while i < len(cleaned_lines):
        line = cleaned_lines[i].strip()

        # Skip empty lines
        if not line:
            i += 1
            continue

        # Check if this line looks like a question
        is_question = False
        question_text = None

        # Pattern 1: Line ends with ?
        if line.rstrip().endswith('?'):
            is_question = True
            question_text = line.rstrip()

        # Pattern 2: Numbered question (1., 2., 3., etc.) not ending with :
        elif re.match(r'^\d+\.\s+\S', line) and not line.rstrip().endswith(':'):
            is_question = True
            question_text = line.rstrip()

        # Pattern 3: Lettered section that's a question (rare)
        elif re.match(r'^[A-Z]\.\s+.+\?', line):
            is_question = True
            question_text = line.rstrip()

        if is_question and question_text:
            # Look ahead for checkbox options
            options_found = []
            j = i + 1

            # Scan next few lines for options
            while j < len(cleaned_lines) and j < i + 10:
                next_line = cleaned_lines[j].strip().lower()

                # Check for single-word options
                if next_line in checkbox_options:
                    options_found.append(cleaned_lines[j].strip())
                # Check for compound options
                elif next_line in compound_options:
                    options_found.append(cleaned_lines[j].strip())
                # Check for selection markers
                elif next_line.startswith('<') or next_line in ['-', '1', 'x']:
                    # Selection indicator, skip
                    pass
                # Stop if we hit another question or section
                elif (re.match(r'^\d+\.\s+\S', cleaned_lines[j].strip()) or
                      re.match(r'^[A-Z]\.\s+', cleaned_lines[j].strip()) or
                      cleaned_lines[j].strip().endswith('?') or
                      cleaned_lines[j].strip().endswith(':')):
                    break

                j += 1

            if options_found:
                questions.append({
                    'question': question_text,
                    'options': options_found,
                    'line_number': i + 1,
                    'type': _classify_options(options_found)
                })

        i += 1

    return questions


def _classify_options(options: List[str]) -> str:
    """Classify the type of checkbox based on options"""
    options_lower = {o.lower() for o in options}

    if options_lower == {'yes', 'no'}:
        return 'yes_no'
    elif options_lower <= {'m', 'f', 'x', 'male', 'female'}:
        return 'gender'
    elif options_lower == {'paper check', 'direct deposit'}:
        return 'payment_method'
    elif options_lower == {'checking account', 'savings account'}:
        return 'account_type'
    elif len(options) > 2:
        return 'multi_select'
    else:
        return 'binary'


def normalize_text(text: str) -> str:
    """Normalize text for comparison"""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def similarity(a: str, b: str) -> float:
    """Calculate similarity between two strings"""
    return SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()


def validate_checkbox_results(raw_text_questions: List[Dict],
                               checkbox_results: Dict) -> Dict:
    """
    Compare extracted questions from rawText against spatial clustering results.

    Returns validation report with:
    - matched: Questions found in both sources
    - missing_in_spatial: Questions in rawText but not in spatial results
    - extra_in_spatial: Questions in spatial results but not in rawText
    - mismatched: Questions where options don't match
    """
    spatial_mappings = checkbox_results.get('field_mappings', {})
    spatial_clusters = checkbox_results.get('clusters', [])

    # Build list of spatial questions
    spatial_questions = []
    for cluster in spatial_clusters:
        if cluster.get('question'):
            spatial_questions.append({
                'question': cluster['question'],
                'options': [o['label'] for o in cluster.get('options', [])],
                'selected': cluster.get('selected_values', []),
                'type': cluster.get('type', 'unknown')
            })

    # Match raw text questions to spatial questions
    matched = []
    missing_in_spatial = []
    raw_text_matched_indices = set()
    spatial_matched_indices = set()

    for i, raw_q in enumerate(raw_text_questions):
        best_match = None
        best_score = 0
        best_j = -1

        for j, spatial_q in enumerate(spatial_questions):
            if j in spatial_matched_indices:
                continue

            score = similarity(raw_q['question'], spatial_q['question'])
            if score > best_score and score > 0.5:
                best_score = score
                best_match = spatial_q
                best_j = j

        if best_match:
            matched.append({
                'raw_text_question': raw_q['question'],
                'spatial_question': best_match['question'],
                'similarity': round(best_score, 3),
                'raw_text_options': raw_q['options'],
                'spatial_options': best_match['options'],
                'spatial_selected': best_match['selected'],
                'options_match': _compare_options(raw_q['options'], best_match['options']),
                'type_match': raw_q['type'] == best_match['type']
            })
            raw_text_matched_indices.add(i)
            spatial_matched_indices.add(best_j)
        else:
            missing_in_spatial.append(raw_q)

    # Find spatial questions not matched to raw text
    extra_in_spatial = [
        spatial_questions[j] for j in range(len(spatial_questions))
        if j not in spatial_matched_indices
    ]

    # Identify mismatches
    mismatched = [m for m in matched if not m['options_match'] or m['similarity'] < 0.8]

    return {
        'summary': {
            'raw_text_questions': len(raw_text_questions),
            'spatial_clusters': len(spatial_questions),
            'matched': len(matched),
            'missing_in_spatial': len(missing_in_spatial),
            'extra_in_spatial': len(extra_in_spatial),
            'mismatched': len(mismatched),
            'match_rate': round(len(matched) / len(raw_text_questions) * 100, 1) if raw_text_questions else 0
        },
        'matched': matched,
        'missing_in_spatial': missing_in_spatial,
        'extra_in_spatial': extra_in_spatial,
        'mismatched': mismatched
    }


def _compare_options(raw_options: List[str], spatial_options: List[str]) -> bool:
    """Check if options match (ignoring order and case)"""
    raw_set = {o.lower().strip() for o in raw_options}
    spatial_set = {o.lower().strip() for o in spatial_options}

    # Allow for partial matches (spatial might have truncated labels)
    if raw_set == spatial_set:
        return True

    # Check if spatial is subset of raw (truncation)
    if len(spatial_set) == len(raw_set):
        matches = 0
        for s in spatial_set:
            for r in raw_set:
                if s in r or r in s or similarity(s, r) > 0.7:
                    matches += 1
                    break
        return matches >= len(raw_set) * 0.8

    return False


def print_validation_report(validation: Dict) -> None:
    """Print a formatted validation report"""
    print("=" * 80)
    print("CHECKBOX VALIDATION REPORT")
    print("=" * 80)

    s = validation['summary']
    print(f"\nSUMMARY:")
    print(f"  Raw text questions found:    {s['raw_text_questions']}")
    print(f"  Spatial clusters found:      {s['spatial_clusters']}")
    print(f"  Successfully matched:        {s['matched']} ({s['match_rate']}%)")
    print(f"  Missing in spatial:          {s['missing_in_spatial']}")
    print(f"  Extra in spatial:            {s['extra_in_spatial']}")
    print(f"  Mismatched (low confidence): {s['mismatched']}")

    if validation['matched']:
        print(f"\n{'='*80}")
        print("MATCHED QUESTIONS")
        print("=" * 80)
        for m in validation['matched'][:15]:  # Limit output
            sim_indicator = "+" if m['similarity'] >= 0.9 else "~"
            opt_indicator = "+" if m['options_match'] else "X"
            print(f"\n  [{sim_indicator}] {m['raw_text_question'][:60]}")
            print(f"      -> {m['spatial_question'][:60]}")
            print(f"      Similarity: {m['similarity']:.0%} | Options match: {opt_indicator}")
            if m['spatial_selected']:
                print(f"      Selected: {m['spatial_selected']}")

    if validation['missing_in_spatial']:
        print(f"\n{'='*80}")
        print("MISSING IN SPATIAL RESULTS (found in rawText but not matched)")
        print("=" * 80)
        for q in validation['missing_in_spatial'][:10]:
            print(f"\n  - {q['question'][:70]}")
            print(f"    Options: {q['options']}")

    if validation['extra_in_spatial']:
        print(f"\n{'='*80}")
        print("EXTRA IN SPATIAL (found in spatial but not in rawText)")
        print("=" * 80)
        for q in validation['extra_in_spatial'][:10]:
            print(f"\n  - {q['question'][:70] if q['question'] else 'NO QUESTION'}")
            print(f"    Options: {q['options']}")

    if validation['mismatched']:
        print(f"\n{'='*80}")
        print("MISMATCHED (low confidence or options don't match)")
        print("=" * 80)
        for m in validation['mismatched'][:10]:
            print(f"\n  Raw:     {m['raw_text_question'][:60]}")
            print(f"  Spatial: {m['spatial_question'][:60]}")
            print(f"  Similarity: {m['similarity']:.0%}")
            print(f"  Raw options:     {m['raw_text_options']}")
            print(f"  Spatial options: {m['spatial_options']}")


def main():
    import sys

    raw_text_file = sys.argv[1] if len(sys.argv) > 1 else 'SURGERYTEST/rawText.txt'
    checkbox_results_file = sys.argv[2] if len(sys.argv) > 2 else 'checkbox_fields_v3.json'

    print(f"Parsing {raw_text_file}...")
    raw_questions = parse_raw_text(raw_text_file)
    print(f"Found {len(raw_questions)} questions with checkbox options\n")

    print("Questions found in rawText:")
    print("-" * 60)
    for q in raw_questions[:20]:
        print(f"  [{q['type']:12}] {q['question'][:50]}")
        print(f"                 Options: {q['options']}")

    print(f"\nLoading {checkbox_results_file}...")
    with open(checkbox_results_file, 'r', encoding='utf-8') as f:
        checkbox_results = json.load(f)

    print("\nValidating...")
    validation = validate_checkbox_results(raw_questions, checkbox_results)

    print_validation_report(validation)

    # Save validation results
    output_file = 'checkbox_validation.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(validation, f, indent=2)
    print(f"\n\nValidation results saved to {output_file}")


if __name__ == '__main__':
    main()
