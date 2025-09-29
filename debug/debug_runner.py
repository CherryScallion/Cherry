#!/usr/bin/env python3
"""
Debug Script Runner for Cherry_Fusion_Net

This script provides an easy way to run debug scripts from the debug folder.
Usage: python debug_runner.py [script_name]
"""

import os
import sys
import subprocess
from pathlib import Path

def list_debug_scripts():
    """List all available debug scripts."""
    debug_dir = Path(__file__).parent / "debug"
    scripts = []
    
    for file in debug_dir.glob("*.py"):
        if file.name != "debug_runner.py":
            scripts.append(file.name)
    
    return sorted(scripts)

def run_debug_script(script_name):
    """Run a debug script."""
    debug_dir = Path(__file__).parent / "debug"
    script_path = debug_dir / script_name
    
    if not script_path.exists():
        print(f"Error: Script '{script_name}' not found in debug folder")
        return False
    
    print(f"Running debug script: {script_name}")
    print("=" * 50)
    
    try:
        # Change to project root directory
        project_root = Path(__file__).parent
        os.chdir(project_root)
        
        # Run the script
        result = subprocess.run([sys.executable, str(script_path)], 
                              capture_output=True, text=True, encoding='utf-8')
        
        # Print output
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
        
        print("=" * 50)
        print(f"Script completed with exit code: {result.returncode}")
        return result.returncode == 0
        
    except Exception as e:
        print(f"Error running script: {e}")
        return False

def main():
    """Main function."""
    if len(sys.argv) < 2:
        print("Cherry_Fusion_Net Debug Script Runner")
        print("=" * 40)
        print("Available debug scripts:")
        
        scripts = list_debug_scripts()
        for i, script in enumerate(scripts, 1):
            print(f"  {i:2d}. {script}")
        
        print("\nUsage: python debug_runner.py <script_name>")
        print("Example: python debug_runner.py debug_channels.py")
        return
    
    script_name = sys.argv[1]
    
    # Add .py extension if not provided
    if not script_name.endswith('.py'):
        script_name += '.py'
    
    success = run_debug_script(script_name)
    
    if success:
        print("Debug script completed successfully!")
    else:
        print("Debug script failed or had errors.")

if __name__ == "__main__":
    main()
