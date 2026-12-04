# Diffusion-Based Phenotypic Extrapolation
# Copyright (C) 2026 Markus Reichold <markus.reichold@ur.de>
# SPDX-License-Identifier: MIT

# ===== Standard Library Imports =====
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple
# ===== Own Modules =====
from settings import setting

class ImageOrganizerBySplitInfo:

    # Sorts the real images of the two held-out cell lines of a cross-validation fold
    # into validation and test folders, as recorded in the fold's split_info.json.
    # Input:  input/ with the WT and KO image folders of the held-out lines and the split_info.json
    # Output: output/WT_val, output/WT_test, output/KO_val, output/KO_test

    #############################################################################################################
    # CONSTRUCTOR

    # Initialize the image organizer by split info.
    # Args:
    #   split_info_name (str): File name of the split info file inside input/. Defaults to "split_info.json".
    #   extensions (Optional[List[str]]): Image extensions to search for. Defaults to ['.png'].
    #   verbose (bool): Print progress messages. Defaults to True.
    def __init__(self, split_info_name: str = "split_info.json", extensions: Optional[List[str]] = None, verbose: bool = True) -> None:

        # Paths from settings
        self.input_folder = setting['pth_input']
        self.output_folder = setting['pth_output']

        self.split_info_name = split_info_name
        self.extensions = [ext.lower() for ext in (extensions if extensions is not None else ['.png'])]
        self.verbose = verbose

        # Classes and splits as named in split_info.json, mapped to the output folder suffixes
        self.classes = ["WT", "KO"]
        self.splits = {"validation": "val", "test": "test"}

        # Create output folder if it doesn't exist
        self.output_folder.mkdir(parents=True, exist_ok=True)

    #############################################################################################################
    # METHODS

    # Load the split info file from the input folder.
    # Returns the parsed dictionary, or None if the file is missing or not valid.
    def load_split_info(self) -> Optional[Dict]:
        split_info_path = self.input_folder / self.split_info_name

        if not split_info_path.is_file():
            print(f"Split info file not found: {split_info_path}")
            return None

        with open(split_info_path, "r", encoding="utf-8") as f:
            split_info = json.load(f)

        # Check that all expected splits and classes are present
        for split in self.splits:
            if split not in split_info:
                print(f"Split '{split}' is missing in {self.split_info_name}!")
                return None
            for cls in self.classes:
                if cls not in split_info[split]:
                    print(f"Class '{cls}' is missing in split '{split}' of {self.split_info_name}!")
                    return None

        return split_info

    # Collect all image files in the input folder (all subfolders) and index them by file name.
    # Returns a dictionary {file name: path} and a list of file names that occur more than once.
    def index_input_images(self) -> Tuple[Dict[str, Path], List[str]]:
        image_index = {}
        duplicates = []

        for img_path in sorted(self.input_folder.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in self.extensions:
                continue
            if img_path.name in image_index:
                duplicates.append(img_path.name)
            else:
                image_index[img_path.name] = img_path

        return image_index, duplicates

    # Get statistics about the split info and the images found before sorting.
    # Returns a dictionary with the expected counts per output folder, the number of
    # images found, the images listed but not found and the images found but not listed.
    def get_statistics(self) -> Optional[Dict]:
        split_info = self.load_split_info()
        if split_info is None:
            return None

        image_index, duplicates = self.index_input_images()

        expected = {}
        listed_names = set()
        missing = []

        for split, suffix in self.splits.items():
            for cls in self.classes:
                names = split_info[split][cls]
                expected[f"{cls}_{suffix}"] = len(names)
                for name in names:
                    listed_names.add(name)
                    if name not in image_index:
                        missing.append(name)

        unlisted = sorted(set(image_index.keys()) - listed_names)

        return {
            "expected": expected,
            "found": len(image_index),
            "missing": missing,
            "unlisted": unlisted,
            "duplicates": duplicates
        }

    # Print detailed statistics about the split info and the images found.
    def print_statistics(self) -> None:
        stats = self.get_statistics()
        if stats is None:
            return

        print(f"\n{'='*60}")
        print(f"SPLIT INFO STATISTICS")
        print(f"{'='*60}")

        print(f"\nImages expected per output folder (from {self.split_info_name}):")
        print("-" * 40)
        for folder, count in stats["expected"].items():
            print(f"  {folder:<8}: {count:5d} images")
        print(f"  {'Total':<8}: {sum(stats['expected'].values()):5d} images")

        print(f"\nImages found in input folder: {stats['found']}")
        print(f"Listed in split info but not found: {len(stats['missing'])}")
        print(f"Found but not listed in split info: {len(stats['unlisted'])}")
        print(f"Duplicate file names in input folder: {len(stats['duplicates'])}")

        # Show a few examples of problems, if any
        for label, names in [("Missing", stats["missing"]), ("Not listed", stats["unlisted"]), ("Duplicates", stats["duplicates"])]:
            if names:
                print(f"\n{label} (first 5):")
                for name in names[:5]:
                    print(f"  {name}")

        print(f"{'='*60}")

    # Copy all images listed in the split info into the four output folders.
    # Images are copied, not moved, so the input folder stays unchanged.
    # Returns a dictionary {output folder: number of copied images}.
    def organize_images_by_split_info(self) -> Dict[str, int]:
        split_info = self.load_split_info()
        if split_info is None:
            return {}

        image_index, duplicates = self.index_input_images()

        if not image_index:
            print("No image files found in input folder!")
            return {}

        # Ambiguous file names cannot be assigned safely
        if duplicates:
            print(f"Found {len(duplicates)} duplicate file names in input folder. Please resolve them first!")
            return {}

        copied = {}
        missing = []

        print(f"Organizing images by split info...")

        for split, suffix in self.splits.items():
            for cls in self.classes:
                folder_name = f"{cls}_{suffix}"
                target_folder = self.output_folder / folder_name
                target_folder.mkdir(exist_ok=True)
                copied[folder_name] = 0

                for name in split_info[split][cls]:
                    src_path = image_index.get(name)
                    if src_path is None:
                        missing.append(name)
                        continue
                    shutil.copy2(src_path, target_folder / name)
                    copied[folder_name] += 1

                if self.verbose:
                    print(f"  {folder_name}: {copied[folder_name]} images copied")

        print(f"\nOrganization complete!")
        print(f"Copied {sum(copied.values())} images")
        print(f"Missing {len(missing)} images (listed in split info but not found)")

        return copied

    # Check that every output folder contains exactly the images listed in the split info.
    # Returns True if all folders match, False otherwise.
    def verify_split(self) -> bool:
        split_info = self.load_split_info()
        if split_info is None:
            return False

        all_ok = True

        print(f"\nVerifying output folders...")

        for split, suffix in self.splits.items():
            for cls in self.classes:
                folder_name = f"{cls}_{suffix}"
                target_folder = self.output_folder / folder_name
                expected_names = set(split_info[split][cls])
                found_names = {p.name for p in target_folder.glob("*") if p.is_file()} if target_folder.is_dir() else set()

                if found_names == expected_names:
                    print(f"  {folder_name}: OK ({len(found_names)} images)")
                else:
                    all_ok = False
                    print(f"  {folder_name}: MISMATCH (expected {len(expected_names)}, found {len(found_names)}, "
                          f"missing {len(expected_names - found_names)}, extra {len(found_names - expected_names)})")

        # Validation and test must not share any image
        for cls in self.classes:
            overlap = set(split_info["validation"][cls]) & set(split_info["test"][cls])
            if overlap:
                all_ok = False
                print(f"  {cls}: {len(overlap)} images are listed in both validation and test!")

        print(f"\nVerification {'passed' if all_ok else 'FAILED'}.")
        return all_ok

    #############################################################################################################
    # CALL

    def __call__(self) -> Dict[str, int]:
        copied = self.organize_images_by_split_info()
        if copied:
            self.verify_split()
        return copied
