"""
Form Filler - Builds a filled-in version of form-fields.json

Data sources:
1. keyValues.csv - OCR extracted key-value pairs
2. checkbox_fields_v3.json - Checkbox results from spatial clustering
3. table-*.csv - Table extractions for wage data
4. rawText.txt - Fallback for similarity matching
"""

import csv
import json
import os
import re
from typing import Dict, List, Optional, Set
from difflib import SequenceMatcher
from pathlib import Path


# Minimum confidence thresholds
MIN_KV_CONFIDENCE = 0.65  # Reject key-value matches below this
MIN_CHECKBOX_CONFIDENCE = 0.6  # Reject checkbox matches below this


def normalize_text(text: str) -> str:
    """Normalize text for comparison"""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def clean_value(value: str) -> str:
    """Clean extracted values - remove leading apostrophes, extra whitespace"""
    if not value:
        return value
    # Remove leading apostrophe (common in CSV exports)
    value = value.lstrip("'")
    # Clean up whitespace
    value = ' '.join(value.split())
    return value


def similarity(a: str, b: str) -> float:
    """Calculate similarity between two strings"""
    return SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()


def load_key_values(filepath: str) -> List[Dict]:
    """Load key-value pairs from CSV"""
    kv_pairs = []
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)  # Skip header
        for row in reader:
            if len(row) >= 3:
                # Remove leading quotes/apostrophes from values
                page = row[0].strip("'\"")
                key = row[1].strip("'\"")
                value = row[2].strip("'\"")

                # Skip if value is empty, SELECTED, or NOT_SELECTED
                # Empty value means field should be blank
                if value in ['SELECTED', 'NOT_SELECTED']:
                    continue

                kv_pairs.append({
                    'page': int(page) if page.isdigit() else 0,
                    'key': key,
                    'value': clean_value(value) if value else None,  # None for empty
                    'confidence': float(row[3].strip("'\"")) if len(row) > 3 else 0,
                    'used': False  # Track if this KV pair has been used
                })
    return kv_pairs


def load_checkbox_results(filepath: str) -> Dict:
    """Load checkbox results from JSON"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_tables(folder: str) -> Dict[str, Dict]:
    """Load table CSV files with metadata"""
    tables = {}
    for i in range(1, 10):  # table-1.csv through table-9.csv
        table_path = os.path.join(folder, f'table-{i}.csv')
        if os.path.exists(table_path):
            with open(table_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                if rows:
                    # Clean all values in the table
                    cleaned_rows = []
                    for row in rows:
                        cleaned_row = {k: clean_value(v) for k, v in row.items()}
                        cleaned_rows.append(cleaned_row)

                    tables[f'table-{i}'] = {
                        'rows': cleaned_rows,
                        'headers': list(rows[0].keys()) if rows else [],
                        'page': i,  # Approximate page based on table number
                        'row_count': len(rows)
                    }
    return tables


def load_form_template(filepath: str) -> Dict:
    """Load form fields template"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def find_best_kv_match(field_name: str, kv_pairs: List[Dict],
                       threshold: float = MIN_KV_CONFIDENCE,
                       used_indices: Set[int] = None) -> Optional[Dict]:
    """Find best matching key-value pair for a field name"""
    if used_indices is None:
        used_indices = set()

    best_match = None
    best_score = threshold
    best_idx = -1

    for idx, kv in enumerate(kv_pairs):
        # Skip already used pairs
        if idx in used_indices or kv.get('used', False):
            continue

        # Skip if value is None (empty field - should stay blank)
        if kv['value'] is None:
            continue

        score = similarity(field_name, kv['key'])
        if score > best_score:
            best_score = score
            best_match = {**kv, 'match_score': score, 'index': idx}
            best_idx = idx

    return best_match


def find_checkbox_value(field_name: str, checkbox_data: Dict,
                        threshold: float = MIN_CHECKBOX_CONFIDENCE) -> Optional[str]:
    """Find checkbox value for a field"""
    clusters = checkbox_data.get('clusters', [])

    best_match = None
    best_score = threshold

    for cluster in clusters:
        question = cluster.get('question', '') or ''
        if not question:
            continue

        score = similarity(field_name, question)
        if score > best_score:
            best_score = score
            selected = cluster.get('selected_values', [])
            if selected:
                val = selected[0]
                best_match = val

    return best_match


def identify_table_type(table_data: Dict) -> str:
    """Identify what type of data a table contains"""
    headers = [h.lower() for h in table_data.get('headers', [])]
    headers_str = ' '.join(headers)

    # Check for wage table indicators
    if any(w in headers_str for w in ['gross', 'wage', 'amount', 'paid']):
        if any(w in headers_str for w in ['last day', 'week ending', 'date']):
            return 'wages'

    # Check for dates table (Part B)
    if any(w in headers_str for w in ['first treatment', 'most recent', 'unable to work']):
        return 'dates'

    return 'unknown'


def extract_wages_from_table(table_data: Dict, is_part_c: bool = False) -> Dict[str, str]:
    """Extract wage data from a wages table"""
    wage_data = {}
    rows = table_data.get('rows', [])
    headers = table_data.get('headers', [])

    if not rows or not headers:
        return wage_data

    # Map header patterns to field types
    date_patterns = ['last day', 'week ending']
    days_patterns = ['days worked', 'no. of days', 'number of days']
    amount_patterns = ['gross', 'amount paid']

    # Find which columns map to which fields
    date_col = None
    days_col = None
    amount_col = None

    for h in headers:
        h_lower = h.lower()
        # Skip "Week No." column - it's just a row number
        if 'week no' in h_lower and 'days' not in h_lower:
            continue
        if any(p in h_lower for p in date_patterns) and date_col is None:
            date_col = h
        elif any(p in h_lower for p in days_patterns) and days_col is None:
            days_col = h
        elif any(p in h_lower for p in amount_patterns) and amount_col is None:
            amount_col = h

    # Extract data for each week
    for i, row in enumerate(rows[:8], 1):  # Up to 8 weeks
        if is_part_c:
            # Part C uses different field names
            if date_col and row.get(date_col):
                wage_data[f'Week {i} - Week ending date (MM/DD/YYYY)'] = row[date_col]
            if days_col and row.get(days_col):
                wage_data[f'Week {i} - No. of days worked'] = row[days_col]
            if amount_col and row.get(amount_col):
                wage_data[f'Week {i} - Gross amount paid'] = row[amount_col]
        else:
            # Part A uses these field names
            if date_col and row.get(date_col):
                wage_data[f'Week {i} - Last Day Worked (MM/DD/YYYY)'] = row[date_col]
            if days_col and row.get(days_col):
                wage_data[f'Week {i} - No. of Days Worked'] = row[days_col]
            if amount_col and row.get(amount_col):
                wage_data[f'Week {i} - Gross Amount Paid'] = row[amount_col]

    return wage_data


def assign_tables_to_sections(tables: Dict) -> Dict[str, Dict]:
    """
    Assign tables to form sections based on page order and content.
    Tables are sequential by page order.

    Typical layout:
    - table-1: Part A wages (page 4-5 area)
    - table-2 to table-5: Additional Part A data or Part B dates
    - table-6+: Part C wages (page 6-7 area)
    """
    assigned = {
        'partA_wages': None,
        'partB_dates': None,
        'partC_wages': None
    }

    # Sort tables by number (which correlates with page order)
    sorted_tables = sorted(tables.items(), key=lambda x: int(x[0].split('-')[1]))

    wages_tables = []

    for table_name, table_data in sorted_tables:
        table_type = identify_table_type(table_data)

        if table_type == 'wages':
            wages_tables.append((table_name, table_data))
        elif table_type == 'dates' and assigned['partB_dates'] is None:
            assigned['partB_dates'] = table_data

    # Assign wages tables - first one to Part A, last one to Part C
    if wages_tables:
        assigned['partA_wages'] = wages_tables[0][1]
        if len(wages_tables) > 1:
            assigned['partC_wages'] = wages_tables[-1][1]

    return assigned


def fill_form(template: Dict, kv_pairs: List[Dict], checkbox_data: Dict,
              tables: Dict) -> Dict:
    """Fill in the form template with extracted data"""

    filled_form = {}
    used_kv_indices = set()  # Track which KV pairs have been used

    stats = {
        'total_fields': 0,
        'filled_fields': 0,
        'from_kv': 0,
        'from_checkbox': 0,
        'from_table': 0,
        'blank_intentional': 0,
        'unfilled': []
    }

    # Assign tables to sections
    table_assignments = assign_tables_to_sections(tables)

    # Extract wage data from assigned tables
    partA_wages = {}
    partC_wages = {}

    if table_assignments['partA_wages']:
        partA_wages = extract_wages_from_table(table_assignments['partA_wages'], is_part_c=False)
    if table_assignments['partC_wages']:
        partC_wages = extract_wages_from_table(table_assignments['partC_wages'], is_part_c=True)

    for section_key, section_data in template.items():
        section_name = section_data.get('section', section_key)
        fields = section_data.get('fields', [])
        source = section_data.get('source', 'kv')

        filled_section = {
            'section': section_name,
            'fields': []
        }

        # Determine which wage data to use for this section
        if 'partC' in section_key:
            wage_data = partC_wages
        else:
            wage_data = partA_wages

        for field in fields:
            field_name = field['name']
            field_type = field.get('type', 'text')
            stats['total_fields'] += 1

            filled_field = {
                'name': field_name,
                'type': field_type,
                'value': None,
                'source': None,
                'confidence': None
            }

            # Copy options if present
            if 'options' in field:
                filled_field['options'] = field['options']

            value = None
            source_type = None
            confidence = None

            # Strategy 1: Check tables for wage fields
            if source == 'table' or 'Week' in field_name:
                if field_name in wage_data:
                    value = wage_data[field_name]
                    source_type = 'table'
                    confidence = 1.0

            # Strategy 2: Check checkboxes for yes/no and select fields
            if value is None and field_type in ['yes/no', 'select']:
                cb_value = find_checkbox_value(field_name, checkbox_data)
                if cb_value:
                    value = cb_value
                    source_type = 'checkbox'
                    confidence = 0.9

            # Strategy 3: Check key-value pairs (with deduplication)
            if value is None:
                kv_match = find_best_kv_match(field_name, kv_pairs,
                                              used_indices=used_kv_indices)
                if kv_match:
                    # Check if the matched KV has an empty value (intentionally blank)
                    if kv_match['value'] is None or kv_match['value'] == '':
                        # Field should be blank - don't fill it
                        stats['blank_intentional'] += 1
                    else:
                        value = kv_match['value']
                        source_type = 'key_value'
                        confidence = kv_match['match_score']
                        # Mark this KV pair as used
                        used_kv_indices.add(kv_match['index'])

            # Strategy 4: For select fields, check if any option appears in unused KV values
            if value is None and field_type == 'select' and 'options' in field:
                for idx, kv in enumerate(kv_pairs):
                    if idx in used_kv_indices:
                        continue
                    if kv['value'] and kv['value'] in field['options']:
                        value = kv['value']
                        source_type = 'option_match'
                        confidence = 0.8
                        used_kv_indices.add(idx)
                        break

            filled_field['value'] = value
            filled_field['source'] = source_type
            filled_field['confidence'] = round(confidence, 3) if confidence else None

            if value:
                stats['filled_fields'] += 1
                if source_type == 'key_value':
                    stats['from_kv'] += 1
                elif source_type == 'checkbox':
                    stats['from_checkbox'] += 1
                elif source_type in ['table', 'option_match']:
                    stats['from_table'] += 1
            else:
                stats['unfilled'].append(f"{section_key}.{field_name}")

            filled_section['fields'].append(filled_field)

        filled_form[section_key] = filled_section

    return filled_form, stats


def print_summary(filled_form: Dict, stats: Dict):
    """Print a summary of the filled form"""
    print("=" * 80)
    print("FORM FILL SUMMARY")
    print("=" * 80)

    pct = stats['filled_fields']/stats['total_fields']*100 if stats['total_fields'] > 0 else 0
    print(f"\nTotal fields: {stats['total_fields']}")
    print(f"Filled fields: {stats['filled_fields']} ({pct:.1f}%)")
    print(f"  - From key-values: {stats['from_kv']}")
    print(f"  - From checkboxes: {stats['from_checkbox']}")
    print(f"  - From tables: {stats['from_table']}")
    print(f"Intentionally blank: {stats['blank_intentional']}")
    print(f"Unfilled: {len(stats['unfilled'])}")

    print("\n" + "=" * 80)
    print("FILLED VALUES BY SECTION")
    print("=" * 80)

    for section_key, section_data in filled_form.items():
        filled_in_section = [f for f in section_data['fields'] if f['value']]
        if not filled_in_section:
            continue

        print(f"\n--- {section_data['section']} ---")
        for field in section_data['fields']:
            if field['value']:
                conf = f" [{field['confidence']:.0%}]" if field['confidence'] else ""
                src = f" ({field['source']})" if field['source'] else ""
                val = str(field['value'])[:40]
                name = field['name'][:40]
                print(f"  {name:40} = {val}{conf}{src}")

    if stats['unfilled']:
        print("\n" + "=" * 80)
        print(f"UNFILLED FIELDS ({len(stats['unfilled'])})")
        print("=" * 80)
        for field in stats['unfilled'][:30]:
            print(f"  - {field}")
        if len(stats['unfilled']) > 30:
            print(f"  ... and {len(stats['unfilled']) - 30} more")


def main():
    import sys

    # Default paths
    base_folder = sys.argv[1] if len(sys.argv) > 1 else 'SURGERYTEST'

    kv_path = os.path.join(base_folder, 'keyValues.csv')
    checkbox_path = 'checkbox_fields_v3.json'
    template_path = 'form-fields.json'
    output_folder = 'outputs'

    # Ensure output folder exists
    Path(output_folder).mkdir(exist_ok=True)

    print(f"Loading data from {base_folder}...")

    # Load all data sources
    kv_pairs = load_key_values(kv_path)
    print(f"  Loaded {len(kv_pairs)} key-value pairs (excluding empty/checkbox values)")

    checkbox_data = load_checkbox_results(checkbox_path)
    print(f"  Loaded {len(checkbox_data.get('clusters', []))} checkbox clusters")

    tables = load_tables(base_folder)
    print(f"  Loaded {len(tables)} tables")
    for name, data in tables.items():
        print(f"    - {name}: {data['row_count']} rows, type={identify_table_type(data)}")

    template = load_form_template(template_path)
    print(f"  Loaded {len(template)} form sections")

    # Fill the form
    print("\nFilling form...")
    filled_form, stats = fill_form(template, kv_pairs, checkbox_data, tables)

    # Print summary
    print_summary(filled_form, stats)

    # Save outputs
    output_file = os.path.join(output_folder, 'filled_form.json')
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'filled_form': filled_form,
            'stats': {k: v for k, v in stats.items() if k != 'unfilled'},
            'unfilled_fields': stats['unfilled']
        }, f, indent=2)
    print(f"\n\nFilled form saved to {output_file}")

    # Also save a simple key-value version (only filled fields)
    simple_output = {}
    for section_key, section_data in filled_form.items():
        for field in section_data['fields']:
            if field['value']:
                simple_output[field['name']] = field['value']

    simple_file = os.path.join(output_folder, 'filled_form_simple.json')
    with open(simple_file, 'w', encoding='utf-8') as f:
        json.dump(simple_output, f, indent=2)
    print(f"Simple key-value form saved to {simple_file}")


if __name__ == '__main__':
    main()
