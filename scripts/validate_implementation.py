#!/usr/bin/env python3
"""
Implementation Validation Script

Comprehensive validation of all implementation components.
Checks code structure, dependencies, documentation, and reproducibility.

Usage:
    python scripts/validate_implementation.py --full
    python scripts/validate_implementation.py --quick
    python scripts/validate_implementation.py --check-data

Author: Taoufik Belkebir
Date: 2025-10-29
"""

import os
import sys
import subprocess
from pathlib import Path
import importlib.util

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.logger import get_logger, log_section_header

logger = get_logger(__name__)

# ANSI colors for terminal output
GREEN = '\033[92m'
YELLOW = '\033[93m'
RED = '\033[91m'
BLUE = '\033[94m'
RESET = '\033[0m'
BOLD = '\033[1m'


class ValidationReport:
    """Track validation results."""
    
    def __init__(self):
        self.checks = []
        self.passed = 0
        self.failed = 0
        self.warnings = 0
    
    def add_pass(self, check_name, message=""):
        """Record passed check."""
        self.checks.append(('PASS', check_name, message))
        self.passed += 1
        logger.info(f"{GREEN}[OK]{RESET} {check_name}")
        if message:
            logger.info(f"  {message}")
    
    def add_fail(self, check_name, message=""):
        """Record failed check."""
        self.checks.append(('FAIL', check_name, message))
        self.failed += 1
        logger.error(f"{RED}[FAIL]{RESET} {check_name}")
        if message:
            logger.error(f"  {RED}{message}{RESET}")
    
    def add_warning(self, check_name, message=""):
        """Record warning."""
        self.checks.append(('WARN', check_name, message))
        self.warnings += 1
        logger.warning(f"{YELLOW}[WARN]{RESET} {check_name}")
        if message:
            logger.warning(f"  {YELLOW}{message}{RESET}")
    
    def summary(self):
        """Print validation summary."""
        total = len(self.checks)
        logger.info("")
        log_section_header(logger, "VALIDATION SUMMARY")
        logger.info(f"Total checks: {total}")
        logger.info(f"{GREEN}Passed: {self.passed}{RESET}")
        logger.info(f"{RED}Failed: {self.failed}{RESET}")
        logger.info(f"{YELLOW}Warnings: {self.warnings}{RESET}")

        if self.failed == 0:
            logger.info(f"\n{GREEN}{BOLD}[OK] ALL CHECKS PASSED{RESET}")
            return 0
        else:
            logger.info(f"\n{RED}{BOLD}[FAIL] {self.failed} CHECK(S) FAILED{RESET}")
            logger.info("\nFailed checks:")
            for status, check, msg in self.checks:
                if status == 'FAIL':
                    logger.info(f"  - {check}: {msg}")
            return 1


def check_python_version(report):
    """Check Python version >= 3.8."""
    version = sys.version_info
    if version >= (3, 8):
        report.add_pass(
            "Python version",
            f"Python {version.major}.{version.minor}.{version.micro}"
        )
    else:
        report.add_fail(
            "Python version",
            f"Python {version.major}.{version.minor} < 3.8 (required)"
        )


def check_dependencies(report):
    """Check required Python packages."""
    required = {
        'casadi': '3.5.0',
        'numpy': '1.21.0',
        'scipy': '1.7.0',
        'matplotlib': '3.4.0',
        'pandas': '1.3.0',
        'pyaml': '25.4.0',
    }
    
    for package, min_version in required.items():
        try:
            if package == 'yaml':
                package = 'pyyaml'
            spec = importlib.util.find_spec(package)
            if spec is not None:
                report.add_pass(f"Package: {package}")
            else:
                report.add_fail(f"Package: {package}", "Not installed")
        except Exception as e:
            report.add_fail(f"Package: {package}", str(e))


def check_file_structure(report):
    """Check required files and directories exist."""
    required_files = [
        'main_nmpc.py',
        'controller/nmpc_controller.py',
        'model/vehicle.py',
        'utils/history.py',
        'utils/config.py',
        'utils/trajectory.py',
        'utils/publication_plots.py',
        'studies/curvature_study.py',
        'studies/model_mismatch_study.py',
        'studies/disturbance_study.py',
        'scripts/run_all_studies.py',
        'scripts/regenerate_figures.py',
        'REPRODUCIBILITY.md',
        'requirements.txt',
    ]
    
    for filepath in required_files:
        if os.path.exists(filepath):
            report.add_pass(f"File: {filepath}")
        else:
            report.add_fail(f"File: {filepath}", "Not found")
    
    required_dirs = [
        'config',
        'data',
        'controller',
        'model',
        'utils',
        'studies',
        'scripts',
        'simu',
    ]
    
    for dirpath in required_dirs:
        if os.path.isdir(dirpath):
            report.add_pass(f"Directory: {dirpath}")
        else:
            report.add_fail(f"Directory: {dirpath}", "Not found")


def check_code_annotations(report):
    """Check that code has manuscript equation references."""
    
    files_to_check = [
        ('controller/nmpc_controller.py', ['Eq. (', 'Section 3.', 'Theorem']),
        ('model/vehicle.py', ['Eq. (1)', 'Eq. (2)', 'Section 3.2']),
    ]
    
    for filepath, required_refs in files_to_check:
        if not os.path.exists(filepath):
            report.add_fail(f"Annotation check: {filepath}", "File not found")
            continue
        
        with open(filepath, 'r') as f:
            content = f.read()
        
        missing = []
        for ref in required_refs:
            if ref not in content:
                missing.append(ref)
        
        if not missing:
            report.add_pass(f"Annotations: {filepath}")
        else:
            report.add_warning(
                f"Annotations: {filepath}",
                f"Missing references: {', '.join(missing)}"
            )


def check_data_availability(report):
    """Check if simulation data is available."""
    
    scenarios = [
        'sc_carla_town_03_straight_0#010_10',
        'sc_carla_town_03_roundabout_0#010_10',
    ]
    
    data_found = False
    for scenario in scenarios:
        history_path = f'data/histories/x_{scenario}.npy'
        if os.path.exists(history_path):
            data_found = True
            report.add_pass(f"Data: {scenario}", "History found")
        else:
            report.add_warning(
                f"Data: {scenario}",
                "Not found (run simulations to generate)"
            )
    
    if not data_found:
        report.add_warning(
            "Simulation data",
            "No simulation data found. Run: python main_nmpc.py --mode simulation"
        )


def check_study_results(report):
    """Check if study results are available."""
    
    studies = {
        'ablation': 'results/ablation',
        'sensitivity': 'results/sensitivity',
        'curvature': 'results/curvature_study',
        'model_mismatch': 'results/model_mismatch',
        'disturbance': 'results/disturbance_study',
    }
    
    for study_name, study_dir in studies.items():
        if os.path.isdir(study_dir):
            # Check for results CSV
            csv_files = list(Path(study_dir).glob('**/*results.csv'))
            if csv_files:
                report.add_pass(f"Study results: {study_name}")
            else:
                report.add_warning(
                    f"Study results: {study_name}",
                    "Directory exists but no results CSV found"
                )
        else:
            report.add_warning(
                f"Study results: {study_name}",
                f"Not found. Run: python scripts/run_all_studies.py --studies {study_name}"
            )


def check_figure_generation(report):
    """Check if figure generation works."""
    
    # Check if script exists and is importable
    script_path = 'scripts/regenerate_figures.py'
    if not os.path.exists(script_path):
        report.add_fail("Figure generation", "Script not found")
        return
    
    try:
        # Try to import the module
        spec = importlib.util.spec_from_file_location("regenerate_figures", script_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        
        # Check for required functions
        if hasattr(module, 'regenerate_all'):
            report.add_pass("Figure generation", "Script validated")
        else:
            report.add_fail("Figure generation", "regenerate_all() not found")
    except Exception as e:
        report.add_fail("Figure generation", f"Import error: {e}")


def check_documentation(report):
    """Check documentation completeness."""
    
    doc_files = {
        'REPRODUCIBILITY.md': [
            'Installation',
            'Quick Start',
            'Reproducing',
            'Troubleshooting',
        ],
        'README.md': None,  # Optional
    }
    
    for doc_file, required_sections in doc_files.items():
        if not os.path.exists(doc_file):
            if doc_file == 'README.md':
                report.add_warning(f"Documentation: {doc_file}", "Not found (optional)")
            else:
                report.add_fail(f"Documentation: {doc_file}", "Not found")
            continue
        
        if required_sections is None:
            report.add_pass(f"Documentation: {doc_file}")
            continue
        
        with open(doc_file, 'r') as f:
            content = f.read()
        
        missing = []
        for section in required_sections:
            if section.lower() not in content.lower():
                missing.append(section)
        
        if not missing:
            report.add_pass(f"Documentation: {doc_file}")
        else:
            report.add_warning(
                f"Documentation: {doc_file}",
                f"Missing sections: {', '.join(missing)}"
            )


def check_tests(report):
    """Check if test suite exists and can run."""
    
    test_file = 'tests/test_reproducibility.py'
    
    if not os.path.exists(test_file):
        report.add_fail("Test suite", "tests/test_reproducibility.py not found")
        return
    
    # Check if pytest is available
    try:
        import pytest
        report.add_pass("Test framework", "pytest installed")
    except ImportError:
        report.add_warning("Test framework", "pytest not installed (pip install pytest)")
        return
    
    # Check test file structure
    with open(test_file, 'r') as f:
        content = f.read()
    
    if 'class Test' in content and 'def test_' in content:
        report.add_pass("Test suite", "Test structure validated")
    else:
        report.add_fail("Test suite", "Invalid test structure")


def run_quick_validation(report):
    """Run quick validation checks (no dependencies on external data)."""
    logger.info(f"\n{BOLD}Running Quick Validation Checks...{RESET}\n")
    
    check_python_version(report)
    check_dependencies(report)
    check_file_structure(report)
    check_code_annotations(report)
    check_figure_generation(report)
    check_documentation(report)
    check_tests(report)


def run_full_validation(report):
    """Run full validation including data checks."""
    logger.info(f"\n{BOLD}Running Full Validation Checks...{RESET}\n")

    run_quick_validation(report)
    logger.info(f"\n{BOLD}Checking Data Availability...{RESET}\n")
    check_data_availability(report)
    check_study_results(report)


def main():
    """Main validation function."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Validate NMPC implementation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick validation (no data dependencies)
  python scripts/validate_implementation.py --quick
  
  # Full validation (includes data checks)
  python scripts/validate_implementation.py --full
  
  # Check specific component
  python scripts/validate_implementation.py --check-data
  python scripts/validate_implementation.py --check-docs
        """
    )
    
    parser.add_argument('--quick', action='store_true',
                       help='Quick validation (structure and code only)')
    parser.add_argument('--full', action='store_true',
                       help='Full validation (includes data checks)')
    parser.add_argument('--check-data', action='store_true',
                       help='Check data availability only')
    parser.add_argument('--check-docs', action='store_true',
                       help='Check documentation only')
    
    args = parser.parse_args()

    logger.info("")
    log_section_header(logger, "NMPC IMPLEMENTATION VALIDATION")

    report = ValidationReport()

    if args.check_data:
        logger.info(f"\n{BOLD}Checking Data Availability...{RESET}\n")
        check_data_availability(report)
        check_study_results(report)
    elif args.check_docs:
        logger.info(f"\n{BOLD}Checking Documentation...{RESET}\n")
        check_documentation(report)
    elif args.full:
        run_full_validation(report)
    else:
        # Default to quick validation
        run_quick_validation(report)

    return report.summary()


if __name__ == '__main__':
    sys.exit(main())