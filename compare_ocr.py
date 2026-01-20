import json
import csv
import re
import os
from difflib import SequenceMatcher

def load_expected_fields(json_path):
    """Load all expected field names from form-fields.json"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    fields = []
    for section_key, section_data in data.items():
        section_name = section_data.get('section', section_key)
        source = section_data.get('source', 'keyValues')  # 'keyValues' or 'table'
        for field in section_data.get('fields', []):
            fields.append({
                'name': field['name'],
                'type': field.get('type', 'text'),
                'section': section_name,
                'section_key': section_key,
                'optional': field.get('optional', False),
                'conditional': field.get('conditional', None),
                'source': source
            })
    return fields

def load_ocr_keys(csv_path):
    """Load OCR extracted key-value pairs from keyValues.csv"""
    keys = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)  # Skip header
        for row in reader:
            if len(row) >= 4:
                # Remove leading apostrophes from values
                page = row[0].strip("'")
                key = row[1].strip("'")
                value = row[2].strip("'")
                conf_key = row[3].strip("'")
                conf_val = row[4].strip("'") if len(row) > 4 else ""
                keys.append({
                    'page': page,
                    'key': key,
                    'value': value,
                    'conf_key': float(conf_key) if conf_key else 0,
                    'conf_val': float(conf_val) if conf_val else 0,
                    'source': 'keyValues'
                })
    return keys

def load_table_data(table_dir):
    """Load all table CSV files and extract structured data"""
    tables = []

    # Table mapping based on the document structure
    table_files = {
        'table-2.csv': 'employer_info',      # Last Employer(s) table
        'table-3.csv': 'partA_wages',        # Part A wages table
        'table-4.csv': 'partB_dates',        # Part B dates table
        'table-5.csv': 'partC_wages',        # Part C wages table
    }

    for filename, table_type in table_files.items():
        filepath = os.path.join(table_dir, filename)
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                rows = []
                for row in reader:
                    # Stop at confidence scores section
                    if row and row[0].startswith("'Confidence"):
                        break
                    # Clean the row data
                    cleaned = [cell.strip("'") for cell in row if cell]
                    if cleaned and any(c for c in cleaned):
                        rows.append(cleaned)
                if rows:
                    tables.append({
                        'filename': filename,
                        'type': table_type,
                        'headers': rows[0] if rows else [],
                        'data': rows[1:] if len(rows) > 1 else []
                    })
    return tables

def extract_table_fields(tables):
    """Convert table data into field-value pairs for comparison"""
    extracted = []

    for table in tables:
        if table['type'] == 'partA_wages':
            # Part A wages table - Week 1-8 data
            headers = table['headers']  # ['Week No.', 'Last Day Worked (MM/DD/YYYY)', 'No. of Days Worked', 'Gross Amount Paid']
            for row in table['data']:
                if len(row) >= 4 and row[0].isdigit():
                    week_num = row[0]
                    extracted.append({
                        'key': f'Week {week_num} - Last Day Worked (MM/DD/YYYY)',
                        'value': row[1] if len(row) > 1 else '',
                        'source': 'table',
                        'table_type': 'partA_wages'
                    })
                    extracted.append({
                        'key': f'Week {week_num} - No. of Days Worked',
                        'value': row[2] if len(row) > 2 else '',
                        'source': 'table',
                        'table_type': 'partA_wages'
                    })
                    extracted.append({
                        'key': f'Week {week_num} - Gross Amount Paid',
                        'value': row[3] if len(row) > 3 else '',
                        'source': 'table',
                        'table_type': 'partA_wages'
                    })
                elif len(row) >= 4 and 'Calculated' in row[2]:
                    extracted.append({
                        'key': 'Calculated average gross weekly wage',
                        'value': row[3],
                        'source': 'table',
                        'table_type': 'partA_wages'
                    })

        elif table['type'] == 'partC_wages':
            # Part C wages table - Week 1-8 data
            headers = table['headers']  # ['Week No.', 'Week ending date (MM/DD/YYYY)', 'No. of days worked', 'Gross amount paid']
            for row in table['data']:
                if len(row) >= 4 and row[0].isdigit():
                    week_num = row[0]
                    extracted.append({
                        'key': f'Week {week_num} - Week ending date (MM/DD/YYYY)',
                        'value': row[1] if len(row) > 1 else '',
                        'source': 'table',
                        'table_type': 'partC_wages'
                    })
                    extracted.append({
                        'key': f'Week {week_num} - No. of days worked',
                        'value': row[2] if len(row) > 2 else '',
                        'source': 'table',
                        'table_type': 'partC_wages'
                    })
                    extracted.append({
                        'key': f'Week {week_num} - Gross amount paid',
                        'value': row[3] if len(row) > 3 else '',
                        'source': 'table',
                        'table_type': 'partC_wages'
                    })
                elif len(row) >= 4 and 'Calculated' in row[2]:
                    extracted.append({
                        'key': 'Calculated average gross weekly wage',
                        'value': row[3],
                        'source': 'table',
                        'table_type': 'partC_wages'
                    })

        elif table['type'] == 'partB_dates':
            # Part B dates table - Treatment dates
            for row in table['data']:
                if len(row) >= 4:
                    label = row[0]
                    # Combine month/day/year
                    date_val = f"{row[1]}/{row[2]}/{row[3]}" if len(row) >= 4 else ''
                    if 'first treatment' in label.lower():
                        extracted.append({
                            'key': '7.a. Date of your first treatment for this disability',
                            'value': date_val,
                            'source': 'table',
                            'table_type': 'partB_dates'
                        })
                    elif 'most recent treatment' in label.lower():
                        extracted.append({
                            'key': '7.b. Date of your most recent treatment for this disability',
                            'value': date_val,
                            'source': 'table',
                            'table_type': 'partB_dates'
                        })
                    elif 'unable to work' in label.lower():
                        extracted.append({
                            'key': '7.c. Date Claimant was unable to work because of this disability',
                            'value': date_val,
                            'source': 'table',
                            'table_type': 'partB_dates'
                        })
                    elif 'able to perform work' in label.lower():
                        extracted.append({
                            'key': '7.d. Date Claimant will again be able to perform work',
                            'value': date_val,
                            'source': 'table',
                            'table_type': 'partB_dates'
                        })

        elif table['type'] == 'employer_info':
            # Employer info table
            if len(table['data']) > 0:
                row = table['data'][0]
                headers = table['headers']
                for i, header in enumerate(headers):
                    if i < len(row) and row[i]:
                        extracted.append({
                            'key': header,
                            'value': row[i],
                            'source': 'table',
                            'table_type': 'employer_info'
                        })

    return extracted

def normalize(text):
    """Normalize text for comparison"""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def similarity(a, b):
    """Calculate similarity ratio between two strings"""
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()

def is_generic_key(key):
    """Check if a key is a generic checkbox/label that shouldn't be matched"""
    generic_keys = {'m', 'f', 'x', 'yes', 'no', 'date', 'date:', 'from:', 'to:',
                    'received', 'claimed', '8.', 'pfl', 'address'}
    normalized = normalize(key)
    return normalized in generic_keys or len(normalized) <= 2

def find_best_match(field_name, ocr_data, threshold=0.65, field_source='keyValues'):
    """Find the best matching OCR key for an expected field"""
    best_match = None
    best_score = 0

    normalized_field = normalize(field_name)

    for ocr in ocr_data:
        # For table fields, only match against table data
        if field_source == 'table' and ocr.get('source') != 'table':
            continue

        # Skip generic keys for keyValues
        if ocr.get('source') == 'keyValues':
            if is_generic_key(ocr['key']):
                continue
            # Skip keys that are just checkbox values
            if ocr.get('value') in ['SELECTED', 'NOT_SELECTED'] and len(ocr['key']) < 10:
                continue

        normalized_key = normalize(ocr['key'])

        # Check for exact match (normalized)
        if normalized_field == normalized_key:
            return ocr, 1.0

        # Check if field name is substantially contained in OCR key
        if len(normalized_field) > 5 and normalized_field in normalized_key:
            score = 0.95
            if score > best_score:
                best_score = score
                best_match = ocr
                continue

        # Check if OCR key is substantially contained in field name
        if len(normalized_key) > 8 and normalized_key in normalized_field:
            score = 0.90
            if score > best_score:
                best_score = score
                best_match = ocr
                continue

        # Fuzzy match
        score = similarity(field_name, ocr['key'])
        if score > best_score and score >= threshold:
            best_score = score
            best_match = ocr

    return best_match, best_score

def main():
    json_path = 'form-fields.json'
    csv_path = 'SURGERYTEST/keyValues.csv'
    table_dir = 'SURGERYTEST'

    print("=" * 80)
    print("OCR FIELD MAPPING COMPARISON REPORT")
    print("=" * 80)

    # Load data
    expected_fields = load_expected_fields(json_path)
    ocr_keys = load_ocr_keys(csv_path)
    tables = load_table_data(table_dir)
    table_fields = extract_table_fields(tables)

    # Combine all OCR data
    all_ocr_data = ocr_keys + table_fields

    print(f"\nTotal expected fields: {len(expected_fields)}")
    print(f"OCR key-value pairs: {len(ocr_keys)}")
    print(f"Table extracted fields: {len(table_fields)}")
    print(f"Tables found: {len(tables)}")

    # Track matches
    matched_fields = []
    missing_fields = []
    matched_ocr_indices = set()

    # Find matches for each expected field
    for field in expected_fields:
        match, score = find_best_match(field['name'], all_ocr_data, field_source=field.get('source', 'keyValues'))
        if match:
            matched_fields.append({
                'expected': field,
                'ocr': match,
                'score': score
            })
            # Track matched indices
            try:
                idx = all_ocr_data.index(match)
                matched_ocr_indices.add(idx)
            except ValueError:
                pass
        else:
            missing_fields.append(field)

    # Find unmatched OCR keys
    unmatched_ocr = [ocr for i, ocr in enumerate(all_ocr_data) if i not in matched_ocr_indices]

    # Report: Matched Fields
    print("\n" + "=" * 80)
    print("MATCHED FIELDS")
    print("=" * 80)

    # Group by section
    sections = {}
    for m in matched_fields:
        section = m['expected']['section']
        if section not in sections:
            sections[section] = []
        sections[section].append(m)

    for section, matches in sorted(sections.items()):
        print(f"\n--- {section} ---")
        for m in matches:
            score_indicator = "EXACT" if m['score'] >= 0.95 else f"{m['score']:.0%}"
            value_preview = str(m['ocr'].get('value', ''))[:50]
            if len(str(m['ocr'].get('value', ''))) > 50:
                value_preview += "..."
            source_tag = f" [TABLE]" if m['ocr'].get('source') == 'table' else ""
            conf = m['ocr'].get('conf_val', 0)
            conf_str = f" (Conf: {conf:.1f}%)" if conf else ""
            print(f"  [{score_indicator}]{source_tag} {m['expected']['name']}")
            print(f"           OCR Key: {m['ocr']['key']}")
            print(f"           Value: {value_preview}{conf_str}")

    # Report: Missing Fields
    print("\n" + "=" * 80)
    print("MISSING FIELDS (not found in OCR output)")
    print("=" * 80)

    missing_by_section = {}
    for field in missing_fields:
        section = field['section']
        if section not in missing_by_section:
            missing_by_section[section] = []
        missing_by_section[section].append(field)

    for section, fields in sorted(missing_by_section.items()):
        print(f"\n--- {section} ---")
        for field in fields:
            tags = []
            if field['optional']:
                tags.append("OPTIONAL")
            if field['conditional']:
                tags.append(f"CONDITIONAL: {field['conditional']}")
            if field.get('source') == 'table':
                tags.append("TABLE")
            tag_str = f" [{', '.join(tags)}]" if tags else ""
            print(f"  - {field['name']}{tag_str}")

    # Report: Unmatched OCR Keys (filtered)
    print("\n" + "=" * 80)
    print("UNMATCHED OCR KEYS (extra keys not in expected fields)")
    print("=" * 80)

    skip_patterns = ['page', 'instructions', 'call', 'mail:', 'fax:', 'email:',
                     'phone:', 'prescribed by', 'question', 'understand', 'complete part',
                     'your health care', 'notify your', 'end of', 'po box', 'web upload',
                     'shelterpoint', 'retain a copy', 'hipaa', 'fraud', 'notification',
                     'db-450', 'db450', 'www.', 'http']

    filtered_unmatched = []
    for ocr in unmatched_ocr:
        key_lower = ocr['key'].lower()
        if any(pattern in key_lower for pattern in skip_patterns):
            continue
        if ocr.get('value') in ['NOT_SELECTED', 'SELECTED'] and len(ocr['key']) <= 3:
            continue
        filtered_unmatched.append(ocr)

    # Separate by source
    kv_unmatched = [o for o in filtered_unmatched if o.get('source') == 'keyValues']
    table_unmatched = [o for o in filtered_unmatched if o.get('source') == 'table']

    print(f"\n--- From Key-Values ({len(kv_unmatched)} items) ---")
    for ocr in kv_unmatched[:20]:
        value_preview = str(ocr.get('value', ''))[:40]
        if len(str(ocr.get('value', ''))) > 40:
            value_preview += "..."
        print(f"  Page {ocr.get('page', '?')}: {ocr['key']} = {value_preview}")
    if len(kv_unmatched) > 20:
        print(f"  ... and {len(kv_unmatched) - 20} more")

    if table_unmatched:
        print(f"\n--- From Tables ({len(table_unmatched)} items) ---")
        for ocr in table_unmatched[:10]:
            print(f"  {ocr['key']} = {ocr.get('value', '')}")

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    required_fields = [f for f in expected_fields if not f['optional'] and not f['conditional']]
    required_missing = [f for f in missing_fields if not f['optional'] and not f['conditional']]
    optional_missing = [f for f in missing_fields if f['optional']]
    conditional_missing = [f for f in missing_fields if f['conditional'] and not f['optional']]

    table_fields_expected = [f for f in expected_fields if f.get('source') == 'table']
    table_fields_matched = [m for m in matched_fields if m['expected'].get('source') == 'table']
    kv_fields_expected = [f for f in expected_fields if f.get('source') != 'table']
    kv_fields_matched = [m for m in matched_fields if m['expected'].get('source') != 'table']

    print(f"\n  OVERALL RESULTS:")
    print(f"  Total Expected Fields:     {len(expected_fields)}")
    print(f"  Fields Matched:            {len(matched_fields)} ({len(matched_fields)/len(expected_fields)*100:.1f}%)")
    print(f"  Fields Missing:            {len(missing_fields)} ({len(missing_fields)/len(expected_fields)*100:.1f}%)")
    print(f"    - Required Missing:      {len(required_missing)}")
    print(f"    - Optional Missing:      {len(optional_missing)}")
    print(f"    - Conditional Missing:   {len(conditional_missing)}")

    print(f"\n  KEY-VALUE EXTRACTION:")
    print(f"  Expected (non-table):      {len(kv_fields_expected)}")
    print(f"  Matched:                   {len(kv_fields_matched)} ({len(kv_fields_matched)/len(kv_fields_expected)*100:.1f}%)" if kv_fields_expected else "  Matched: 0")

    print(f"\n  TABLE EXTRACTION:")
    print(f"  Expected (table):          {len(table_fields_expected)}")
    print(f"  Matched:                   {len(table_fields_matched)} ({len(table_fields_matched)/len(table_fields_expected)*100:.1f}%)" if table_fields_expected else "  Matched: 0")

    # Confidence stats for matched fields
    kv_matches_with_conf = [m for m in matched_fields if m['ocr'].get('conf_val')]
    if kv_matches_with_conf:
        avg_conf = sum(m['ocr']['conf_val'] for m in kv_matches_with_conf) / len(kv_matches_with_conf)
        low_conf = [m for m in kv_matches_with_conf if m['ocr']['conf_val'] < 80]
        print(f"\n  CONFIDENCE (Key-Values):")
        print(f"  Average Confidence:        {avg_conf:.1f}%")
        print(f"  Low Confidence (<80%):     {len(low_conf)} fields")

if __name__ == '__main__':
    main()
