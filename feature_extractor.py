import pefile
import numpy as np
import math
import re
import os

def entropy(data):
    """Calculate entropy of a byte array."""
    if len(data) == 0:
        return 0.0
    counts = np.bincount(data, minlength=256)
    probabilities = counts / len(data)
    return -np.sum([p * math.log2(p) for p in probabilities if p > 0])

def extract_strings(data, min_len=4):
    """Extract ASCII strings from binary."""
    pattern = rb'[\x20-\x7E]{' + str(min_len).encode() + rb',}'
    return re.findall(pattern, data)

# -------------------------
# Main PE Feature Extraction
# -------------------------

def extract_pe_features(file_path):
    """Extract feature map from a PE malware sample safely (static analysis)."""
    try:
        pe = pefile.PE(file_path)
    except Exception as e:
        return {"error": f"Could not parse PE: {e}"}

    features = {}

    # -------------------------
    # 1. File-level features
    # -------------------------
    with open(file_path, "rb") as f:
        raw = f.read()

    features["file_size"] = len(raw)
    features["file_entropy"] = entropy(np.frombuffer(raw, dtype=np.uint8))

    # -------------------------
    # 2. Header Features
    # -------------------------
    features["entry_point"] = pe.OPTIONAL_HEADER.AddressOfEntryPoint
    features["image_base"] = pe.OPTIONAL_HEADER.ImageBase
    features["number_of_sections"] = pe.FILE_HEADER.NumberOfSections
    features["timestamp"] = pe.FILE_HEADER.TimeDateStamp

    # -------------------------
    # 3. Section Features
    # -------------------------
    section_entropies = []
    section_sizes = []
    section_names = []

    for section in pe.sections:
        sec_data = section.get_data()
        section_entropies.append(entropy(np.frombuffer(sec_data, dtype=np.uint8)))
        section_sizes.append(section.SizeOfRawData)
        section_names.append(section.Name.decode(errors="ignore").strip("\x00"))

    features["section_entropies"] = section_entropies
    features["section_sizes"] = section_sizes
    features["section_names"] = section_names

    # -------------------------
    # 4. Import Table Features
    # -------------------------
    imports = []
    try:
        if hasattr(pe, 'DIRECTORY_ENTRY_IMPORT'):
            for entry in pe.DIRECTORY_ENTRY_IMPORT:
                dll = entry.dll.decode(errors="ignore")
                for imp in entry.imports:
                    if imp.name:
                        imports.append(f"{dll}:{imp.name.decode(errors='ignore')}")
    except Exception:
        pass

    features["import_count"] = len(imports)
    features["imports"] = imports[:1000]  # limit for cleaner output

    # -------------------------
    # 5. Export Table Features
    # -------------------------
    exports = []
    try:
        if hasattr(pe, 'DIRECTORY_ENTRY_EXPORT'):
            for exp in pe.DIRECTORY_ENTRY_EXPORT.symbols:
                exports.append(exp.name.decode(errors="ignore"))
    except:
        pass

    features["export_count"] = len(exports)

    # -------------------------
    # 6. Byte Histogram
    # -------------------------
    byte_array = np.frombuffer(raw, dtype=np.uint8)
    features["byte_histogram"] = np.bincount(byte_array, minlength=256).tolist()

    # -------------------------
    # 7. Strings Features
    # -------------------------
    strings = extract_strings(raw)
    features["string_count"] = len(strings)
    features["avg_string_length"] = np.mean([len(s) for s in strings]) if strings else 0

    return features


# -------------------------
# Usage
# -------------------------

if __name__ == "__main__":
    sample_path = "sample.exe"
    if os.path.exists(sample_path):
        feats = extract_pe_features(sample_path)
        for k, v in feats.items():
            print(f"{k}: {str(v)[:120]} ...")  
    else:
        print("Sample file not found.")
