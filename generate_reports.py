#!/usr/bin/env python3
"""
Batch Report Generator
Generates both table reports and visual charts for model performance
"""

import os
import sys
import subprocess
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def run_quick_performance():
    """Run the quick performance analysis"""
    print("🚀 Generating Performance Tables...")
    print("="*60)
    
    try:
        from quick_performance import main as quick_main
        results = quick_main()
        return results
    except Exception as e:
        print(f"❌ Error running quick performance analysis: {e}")
        return None

def run_visual_performance():
    """Run the visual performance analysis"""
    print("\n🎨 Generating Performance Visualizations...")
    print("="*60)
    
    try:
        from visualize_performance import main as visual_main
        results = visual_main()
        return results
    except Exception as e:
        print(f"❌ Error running visual performance analysis: {e}")
        print("💡 This might be due to display/GUI issues. Visual charts require a display.")
        return None

def check_dependencies():
    """Check if all required packages are installed"""
    required_packages = [
        'pandas', 'numpy', 'sklearn', 'matplotlib', 'seaborn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ Missing required packages: {', '.join(missing_packages)}")
        print("💡 Install with: pip install -r requirements.txt")
        return False
    
    return True

def check_data_files():
    """Check if required data files exist"""
    required_files = ['spam.csv']
    missing_files = []
    
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ Missing required files: {', '.join(missing_files)}")
        return False
    
    return True

def save_report_summary(quick_results, visual_results):
    """Save a summary report to file"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"performance_report_{timestamp}.txt"
    
    with open(filename, 'w') as f:
        f.write("SPAM DETECTION MODEL - PERFORMANCE REPORT\n")
        f.write("=" * 60 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        if quick_results and 'performance' in quick_results:
            perf = quick_results['performance']
            f.write("PERFORMANCE METRICS:\n")
            f.write("-" * 30 + "\n")
            f.write(f"Accuracy: {perf['accuracy']:.4f} ({perf['accuracy']*100:.2f}%)\n")
            f.write(f"False Positive Rate: {perf['false_positive_rate']:.2f}%\n")
            f.write(f"False Negative Rate: {perf['false_negative_rate']:.2f}%\n\n")
            
            if perf['recommendations']:
                f.write("RECOMMENDATIONS:\n")
                f.write("-" * 30 + "\n")
                for i, rec in enumerate(perf['recommendations'], 1):
                    f.write(f"{i}. {rec}\n")
            f.write("\n")
        
        if visual_results:
            f.write("GENERATED VISUALIZATIONS:\n")
            f.write("-" * 30 + "\n")
            charts = [
                'confusion_matrix.png',
                'roc_curve.png',
                'precision_recall_curve.png', 
                'feature_importance.png',
                'class_distribution.png',
                'performance_summary.png'
            ]
            
            for chart in charts:
                if os.path.exists(chart):
                    f.write(f"✅ {chart}\n")
                else:
                    f.write(f"❌ {chart} (not generated)\n")
        
        f.write(f"\nReport saved: {filename}\n")
    
    print(f"📄 Summary report saved: {filename}")
    return filename

def main():
    """Main function to generate all reports"""
    print("📊 SPAM DETECTION MODEL - COMPREHENSIVE REPORT GENERATOR")
    print("=" * 80)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Check dependencies
    print("\n🔍 Checking dependencies...")
    if not check_dependencies():
        return False
    
    if not check_data_files():
        return False
    
    print("✅ All dependencies and files found!")
    
    # Generate reports
    quick_results = None
    visual_results = None
    
    try:
        # Always run quick performance (text-based)
        quick_results = run_quick_performance()
        
        # Try to run visual performance (may fail on headless systems)
        try:
            visual_results = run_visual_performance()
        except Exception as e:
            print(f"\n⚠️  Visual charts could not be generated: {e}")
            print("💡 This is normal on systems without display/GUI support")
            print("📊 Text-based performance analysis completed successfully")
        
        # Save summary report
        if quick_results or visual_results:
            report_file = save_report_summary(quick_results, visual_results)
        
        # Final summary
        print(f"\n{'='*80}")
        print("📈 REPORT GENERATION SUMMARY")
        print("="*80)
        
        if quick_results:
            print("✅ Performance tables and analysis: COMPLETED")
        else:
            print("❌ Performance tables and analysis: FAILED")
        
        if visual_results:
            print("✅ Visual charts and graphs: COMPLETED")
            print("📁 Generated chart files:")
            charts = [
                'confusion_matrix.png', 'roc_curve.png', 'precision_recall_curve.png',
                'feature_importance.png', 'class_distribution.png', 'performance_summary.png'
            ]
            for chart in charts:
                if os.path.exists(chart):
                    print(f"   📊 {chart}")
        else:
            print("⚠️  Visual charts and graphs: SKIPPED (no display)")
        
        if quick_results and 'performance' in quick_results:
            accuracy = quick_results['performance']['accuracy']
            print(f"\n🎯 Model Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
            
            if accuracy > 0.95:
                print("🏆 EXCELLENT performance - Production ready!")
            elif accuracy > 0.90:
                print("✅ GOOD performance - Suitable for most use cases")
            else:
                print("⚠️  Performance could be improved")
        
        print(f"\n⏰ Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*80)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error during report generation: {e}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
