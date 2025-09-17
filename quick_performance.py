#!/usr/bin/env python3
"""
Quick Performance Display Script
Displays model performance in tables without requiring GUI/display
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score, 
    precision_score, recall_score, f1_score
)
from spam_detector import SpamDetector
import warnings
warnings.filterwarnings('ignore')

def display_performance_tables():
    """Display performance metrics in formatted tables"""
    print("🚀 Loading spam detection model and evaluating performance...")
    
    # Initialize detector and load data
    detector = SpamDetector()
    messages, labels = detector.load_data('spam.csv')
    
    # Split data to get test predictions
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        messages, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    # Train model and get results
    results = detector.train_model(messages, labels)
    
    # Get predictions for detailed analysis
    y_pred = detector.pipeline.predict(X_test)
    results['y_test'] = y_test
    results['y_pred'] = y_pred
    
    print("\n" + "="*80)
    print("📊 SPAM DETECTION MODEL - PERFORMANCE ANALYSIS")
    print("="*80)
    
    # 1. Overall Performance Metrics
    print("\n📈 OVERALL PERFORMANCE METRICS")
    print("-" * 50)
    
    metrics_data = {
        'Metric': ['Model Accuracy', 'Training Set Size', 'Test Set Size'],
        'Value': [
            f"{results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)",
            f"{results['train_size']:,} messages",
            f"{results['test_size']:,} messages"
        ]
    }
    
    df_overall = pd.DataFrame(metrics_data)
    print(df_overall.to_string(index=False))
    
    # 2. Detailed Classification Metrics
    print(f"\n📋 DETAILED CLASSIFICATION REPORT")
    print("-" * 50)
    print(results['classification_report'])
    
    # 3. Confusion Matrix Analysis
    cm = results['confusion_matrix']
    tn, fp, fn, tp = cm.ravel()
    total = tn + fp + fn + tp
    
    print(f"\n🎯 CONFUSION MATRIX BREAKDOWN")
    print("-" * 50)
    
    cm_data = {
        'Prediction Type': [
            'True Negatives (Ham → Ham)',
            'False Positives (Ham → Spam)', 
            'False Negatives (Spam → Ham)',
            'True Positives (Spam → Spam)'
        ],
        'Count': [tn, fp, fn, tp],
        'Percentage': [
            f"{tn/total*100:.2f}%",
            f"{fp/total*100:.2f}%",
            f"{fn/total*100:.2f}%", 
            f"{tp/total*100:.2f}%"
        ],
        'Impact': [
            '✅ Correct (No Impact)',
            '⚠️  Ham marked as Spam (False Alarm)',
            '❌ Spam missed (Security Risk)',
            '✅ Correct (Spam Caught)'
        ]
    }
    
    df_cm = pd.DataFrame(cm_data)
    print(df_cm.to_string(index=False))
    
    # 4. Key Performance Indicators
    print(f"\n🔍 KEY PERFORMANCE INDICATORS")
    print("-" * 50)
    
    spam_precision = precision_score(results['y_test'], results['y_pred'], pos_label='spam')
    spam_recall = recall_score(results['y_test'], results['y_pred'], pos_label='spam')
    spam_f1 = f1_score(results['y_test'], results['y_pred'], pos_label='spam')
    
    ham_precision = precision_score(results['y_test'], results['y_pred'], pos_label='ham')
    ham_recall = recall_score(results['y_test'], results['y_pred'], pos_label='ham')
    ham_f1 = f1_score(results['y_test'], results['y_pred'], pos_label='ham')
    
    kpi_data = {
        'Class': ['Spam Detection', 'Ham Detection', 'Overall'],
        'Precision': [
            f"{spam_precision:.4f} ({spam_precision*100:.2f}%)",
            f"{ham_precision:.4f} ({ham_precision*100:.2f}%)",
            f"{results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)"
        ],
        'Recall': [
            f"{spam_recall:.4f} ({spam_recall*100:.2f}%)",
            f"{ham_recall:.4f} ({ham_recall*100:.2f}%)",
            f"{results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)"
        ],
        'F1-Score': [
            f"{spam_f1:.4f} ({spam_f1*100:.2f}%)",
            f"{ham_f1:.4f} ({ham_f1*100:.2f}%)",
            f"{(spam_f1 + ham_f1)/2:.4f} ({(spam_f1 + ham_f1)/2*100:.2f}%)"
        ]
    }
    
    df_kpi = pd.DataFrame(kpi_data)
    print(df_kpi.to_string(index=False))
    
    # 5. Error Analysis
    print(f"\n⚡ ERROR ANALYSIS")
    print("-" * 50)
    
    error_rate = (fp + fn) / total * 100
    false_positive_rate = fp / (fp + tn) * 100
    false_negative_rate = fn / (fn + tp) * 100
    
    error_data = {
        'Error Type': [
            'Overall Error Rate',
            'False Positive Rate (Ham → Spam)',
            'False Negative Rate (Spam → Ham)',
            'Missed Spam Messages',
            'False Spam Alerts'
        ],
        'Value': [
            f"{error_rate:.2f}%",
            f"{false_positive_rate:.2f}%",
            f"{false_negative_rate:.2f}%",
            f"{fn} out of {fn+tp} spam messages",
            f"{fp} out of {fp+tn} ham messages"
        ],
        'Impact Level': [
            '🟡 Medium' if error_rate > 5 else '🟢 Low',
            '🟡 Medium' if false_positive_rate > 2 else '🟢 Low',
            '🔴 High' if false_negative_rate > 5 else '🟡 Medium' if false_negative_rate > 2 else '🟢 Low',
            '🔴 Critical' if fn > 20 else '🟡 Moderate' if fn > 10 else '🟢 Good',
            '🟡 Moderate' if fp > 5 else '🟢 Good'
        ]
    }
    
    df_error = pd.DataFrame(error_data)
    print(df_error.to_string(index=False))
    
    # 6. Model Recommendations
    print(f"\n💡 MODEL PERFORMANCE ASSESSMENT")
    print("-" * 50)
    
    if results['accuracy'] > 0.95:
        performance_level = "🏆 EXCELLENT"
    elif results['accuracy'] > 0.90:
        performance_level = "✅ GOOD"
    elif results['accuracy'] > 0.85:
        performance_level = "⚠️  FAIR"
    else:
        performance_level = "❌ NEEDS IMPROVEMENT"
    
    print(f"Performance Level: {performance_level}")
    print(f"Accuracy Score: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    
    # Recommendations
    recommendations = []
    if false_negative_rate > 10:
        recommendations.append("🔴 High false negative rate - consider tuning for better spam detection")
    if false_positive_rate > 5:
        recommendations.append("🟡 High false positive rate - may cause user frustration")
    if results['accuracy'] > 0.98:
        recommendations.append("🏆 Excellent performance - model is production ready")
    if fn > 20:
        recommendations.append("⚠️  Consider additional training data for better spam detection")
    
    if recommendations:
        print(f"\n📝 RECOMMENDATIONS:")
        for i, rec in enumerate(recommendations, 1):
            print(f"{i}. {rec}")
    else:
        print(f"\n🎉 Model performance is excellent with no major concerns!")
    
    print(f"\n{'='*80}")
    print("✅ Performance analysis complete!")
    print("💡 Run 'python visualize_performance.py' for detailed charts and graphs")
    print("="*80)
    
    return {
        'accuracy': results['accuracy'],
        'confusion_matrix': cm,
        'false_positive_rate': false_positive_rate,
        'false_negative_rate': false_negative_rate,
        'recommendations': recommendations
    }

def test_sample_predictions():
    """Test the model with sample messages and display results"""
    print("\n" + "="*80)
    print("🧪 SAMPLE PREDICTION TESTING")
    print("="*80)
    
    # Initialize detector
    detector = SpamDetector()
    
    # Try to load existing model, otherwise train new one
    try:
        detector.load_model('spam_model.pkl')
        print("✅ Loaded existing trained model")
    except:
        print("🔄 Training new model...")
        messages, labels = detector.load_data('spam.csv')
        detector.train_model(messages, labels)
        print("✅ Model training complete")
    
    # Test messages
    test_messages = [
        ("FREE! Win a £1000 cash prize! Text WIN to 12345 now!", "Expected: SPAM"),
        ("URGENT! You have won a lottery! Call 09001234567 to claim!", "Expected: SPAM"),
        ("Congratulations! Click here to claim your free iPhone!", "Expected: SPAM"),
        ("Hey, how are you doing? Want to grab lunch tomorrow?", "Expected: HAM"),
        ("Thanks for the meeting today. I'll send the documents.", "Expected: HAM"),
        ("Can you pick up some milk on your way home? Thanks!", "Expected: HAM"),
        ("Limited time offer! 50% off everything! Buy now!", "Expected: SPAM"),
        ("Meeting moved to 3 PM in conference room B", "Expected: HAM")
    ]
    
    print("\n📱 TESTING SAMPLE MESSAGES")
    print("-" * 80)
    
    results = []
    for i, (message, expected) in enumerate(test_messages, 1):
        result = detector.predict(message)
        prediction = result['prediction'].upper()
        confidence = result['confidence']
        
        # Determine if prediction matches expectation
        expected_class = expected.split(": ")[1]
        is_correct = "✅" if prediction == expected_class else "❌"
        
        print(f"\n{i}. Message: \"{message[:60]}{'...' if len(message) > 60 else ''}\"")
        print(f"   {expected}")
        print(f"   Prediction: {prediction} (Confidence: {confidence:.3f}) {is_correct}")
        
        results.append({
            'message': message,
            'expected': expected_class,
            'predicted': prediction,
            'confidence': confidence,
            'correct': prediction == expected_class
        })
    
    # Summary
    correct_predictions = sum(1 for r in results if r['correct'])
    total_predictions = len(results)
    
    print(f"\n📊 SAMPLE TEST SUMMARY")
    print("-" * 30)
    print(f"Correct Predictions: {correct_predictions}/{total_predictions} ({correct_predictions/total_predictions*100:.1f}%)")
    
    return results

def main():
    """Main function"""
    try:
        # Display performance tables
        performance_data = display_performance_tables()
        
        # Test sample predictions
        sample_results = test_sample_predictions()
        
        return {
            'performance': performance_data,
            'samples': sample_results
        }
        
    except Exception as e:
        print(f"❌ Error during performance analysis: {e}")
        print("💡 Make sure 'spam.csv' exists and run 'pip install -r requirements.txt'")
        return None

if __name__ == "__main__":
    main()
