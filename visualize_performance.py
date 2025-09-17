import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, accuracy_score, precision_score, 
    recall_score, f1_score
)
from sklearn.model_selection import train_test_split
import joblib
from spam_detector import SpamDetector
import warnings
warnings.filterwarnings('ignore')

class PerformanceVisualizer:
    def __init__(self):
        self.detector = SpamDetector()
        self.results = None
        self.X_test = None
        self.y_test = None
        self.y_pred = None
        self.y_pred_proba = None
        
        # Set style for better plots
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
    def load_and_evaluate_model(self):
        """Load data, train model, and get predictions"""
        print("Loading dataset and evaluating model...")
        
        # Load data
        messages, labels = self.detector.load_data('spam.csv')
        
        # Split data
        X_train, self.X_test, y_train, self.y_test = train_test_split(
            messages, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        # Train model
        self.detector.train_model(messages, labels)
        
        # Get predictions
        self.y_pred = self.detector.pipeline.predict(self.X_test)
        self.y_pred_proba = self.detector.pipeline.predict_proba(self.X_test)
        
        # Calculate metrics
        self.results = {
            'accuracy': accuracy_score(self.y_test, self.y_pred),
            'precision': precision_score(self.y_test, self.y_pred, pos_label='spam'),
            'recall': recall_score(self.y_test, self.y_pred, pos_label='spam'),
            'f1': f1_score(self.y_test, self.y_pred, pos_label='spam'),
            'classification_report': classification_report(self.y_test, self.y_pred),
            'confusion_matrix': confusion_matrix(self.y_test, self.y_pred)
        }
        
        print("Model evaluation complete!")
        return self.results
    
    def create_performance_table(self):
        """Create a formatted performance metrics table"""
        print("\n" + "="*60)
        print("MODEL PERFORMANCE METRICS")
        print("="*60)
        
        # Overall metrics
        metrics_data = {
            'Metric': ['Accuracy', 'Precision (Spam)', 'Recall (Spam)', 'F1-Score (Spam)'],
            'Score': [
                f"{self.results['accuracy']:.4f}",
                f"{self.results['precision']:.4f}",
                f"{self.results['recall']:.4f}",
                f"{self.results['f1']:.4f}"
            ],
            'Percentage': [
                f"{self.results['accuracy']*100:.2f}%",
                f"{self.results['precision']*100:.2f}%",
                f"{self.results['recall']*100:.2f}%",
                f"{self.results['f1']*100:.2f}%"
            ]
        }
        
        df_metrics = pd.DataFrame(metrics_data)
        print(df_metrics.to_string(index=False))
        
        # Detailed classification report
        print(f"\n{'-'*60}")
        print("DETAILED CLASSIFICATION REPORT")
        print(f"{'-'*60}")
        print(self.results['classification_report'])
        
        # Confusion matrix details
        cm = self.results['confusion_matrix']
        tn, fp, fn, tp = cm.ravel()
        
        print(f"\n{'-'*60}")
        print("CONFUSION MATRIX BREAKDOWN")
        print(f"{'-'*60}")
        cm_data = {
            'Metric': ['True Negatives (Ham correctly classified)', 
                      'False Positives (Ham classified as Spam)',
                      'False Negatives (Spam classified as Ham)',
                      'True Positives (Spam correctly classified)'],
            'Count': [tn, fp, fn, tp],
            'Percentage': [
                f"{tn/(tn+fp+fn+tp)*100:.2f}%",
                f"{fp/(tn+fp+fn+tp)*100:.2f}%", 
                f"{fn/(tn+fp+fn+tp)*100:.2f}%",
                f"{tp/(tn+fp+fn+tp)*100:.2f}%"
            ]
        }
        
        df_cm = pd.DataFrame(cm_data)
        print(df_cm.to_string(index=False))
        
        return df_metrics, df_cm
    
    def plot_confusion_matrix(self):
        """Create confusion matrix visualization"""
        plt.figure(figsize=(8, 6))
        
        cm = self.results['confusion_matrix']
        labels = ['Ham', 'Spam']
        
        # Create heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=labels, yticklabels=labels,
                   cbar_kws={'label': 'Count'})
        
        plt.title('Confusion Matrix\nSpam Detection Model', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        
        # Add percentages
        total = cm.sum()
        for i in range(len(labels)):
            for j in range(len(labels)):
                plt.text(j+0.5, i+0.7, f'({cm[i,j]/total*100:.1f}%)', 
                        ha='center', va='center', fontsize=10, color='red')
        
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Confusion matrix saved as 'confusion_matrix.png'")
    
    def plot_roc_curve(self):
        """Create ROC curve visualization"""
        plt.figure(figsize=(8, 6))
        
        # Get probabilities for spam class
        y_test_binary = (self.y_test == 'spam').astype(int)
        spam_proba = self.y_pred_proba[:, 1]  # Probability of spam class
        
        # Calculate ROC curve
        fpr, tpr, _ = roc_curve(y_test_binary, spam_proba)
        roc_auc = auc(fpr, tpr)
        
        # Plot ROC curve
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC Curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random Classifier')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curve - Spam Detection Model', fontsize=16, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ ROC curve saved as 'roc_curve.png' (AUC: {roc_auc:.3f})")
        return roc_auc
    
    def plot_precision_recall_curve(self):
        """Create Precision-Recall curve visualization"""
        plt.figure(figsize=(8, 6))
        
        # Get probabilities for spam class
        y_test_binary = (self.y_test == 'spam').astype(int)
        spam_proba = self.y_pred_proba[:, 1]
        
        # Calculate precision-recall curve
        precision, recall, _ = precision_recall_curve(y_test_binary, spam_proba)
        pr_auc = auc(recall, precision)
        
        # Plot PR curve
        plt.plot(recall, precision, color='blue', lw=2, 
                label=f'PR Curve (AUC = {pr_auc:.3f})')
        
        # Add baseline (random classifier)
        baseline = sum(y_test_binary) / len(y_test_binary)
        plt.axhline(y=baseline, color='red', linestyle='--', 
                   label=f'Random Classifier ({baseline:.3f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curve - Spam Detection Model', 
                 fontsize=16, fontweight='bold')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('precision_recall_curve.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ Precision-Recall curve saved as 'precision_recall_curve.png' (AUC: {pr_auc:.3f})")
        return pr_auc
    
    def plot_feature_importance(self, top_n=20):
        """Visualize top TF-IDF features"""
        plt.figure(figsize=(12, 8))
        
        # Get feature names and importance
        vectorizer = self.detector.pipeline.named_steps['tfidf']
        classifier = self.detector.pipeline.named_steps['classifier']
        
        feature_names = vectorizer.get_feature_names_out()
        
        # Get log probabilities (feature importance)
        spam_log_probs = classifier.feature_log_prob_[1]  # Spam class
        ham_log_probs = classifier.feature_log_prob_[0]   # Ham class
        
        # Calculate feature importance as difference
        feature_importance = spam_log_probs - ham_log_probs
        
        # Get top features
        top_indices = np.argsort(feature_importance)[-top_n:]
        top_features = [feature_names[i] for i in top_indices]
        top_scores = feature_importance[top_indices]
        
        # Create horizontal bar plot
        plt.barh(range(len(top_features)), top_scores, color='skyblue', alpha=0.7)
        plt.yticks(range(len(top_features)), top_features)
        plt.xlabel('Feature Importance (Log Probability Difference)', fontsize=12)
        plt.title(f'Top {top_n} Features for Spam Detection', fontsize=16, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='x')
        
        # Add value labels
        for i, v in enumerate(top_scores):
            plt.text(v + 0.01, i, f'{v:.2f}', va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ Feature importance chart saved as 'feature_importance.png'")
        return top_features, top_scores
    
    def plot_class_distribution(self):
        """Visualize class distribution in dataset"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Original dataset distribution
        messages, labels = self.detector.load_data('spam.csv')
        unique, counts = np.unique(labels, return_counts=True)
        
        colors = ['lightgreen', 'lightcoral']
        ax1.pie(counts, labels=unique, autopct='%1.1f%%', colors=colors, startangle=90)
        ax1.set_title('Dataset Class Distribution\n(Total Messages)', fontsize=14, fontweight='bold')
        
        # Test set distribution
        unique_test, counts_test = np.unique(self.y_test, return_counts=True)
        ax2.pie(counts_test, labels=unique_test, autopct='%1.1f%%', colors=colors, startangle=90)
        ax2.set_title('Test Set Class Distribution\n(Used for Evaluation)', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('class_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Class distribution chart saved as 'class_distribution.png'")
    
    def plot_performance_summary(self):
        """Create a comprehensive performance summary chart"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Metrics bar chart
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        scores = [self.results['accuracy'], self.results['precision'], 
                 self.results['recall'], self.results['f1']]
        
        bars = ax1.bar(metrics, scores, color=['skyblue', 'lightgreen', 'orange', 'pink'])
        ax1.set_ylim([0, 1])
        ax1.set_ylabel('Score')
        ax1.set_title('Model Performance Metrics', fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 2. Confusion Matrix Heatmap
        cm = self.results['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2,
                   xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
        ax2.set_title('Confusion Matrix', fontweight='bold')
        ax2.set_xlabel('Predicted')
        ax2.set_ylabel('Actual')
        
        # 3. Class distribution
        unique_test, counts_test = np.unique(self.y_test, return_counts=True)
        ax3.pie(counts_test, labels=unique_test, autopct='%1.1f%%', 
               colors=['lightgreen', 'lightcoral'], startangle=90)
        ax3.set_title('Test Set Distribution', fontweight='bold')
        
        # 4. Error Analysis
        cm = self.results['confusion_matrix']
        tn, fp, fn, tp = cm.ravel()
        error_types = ['True\nNegatives', 'False\nPositives', 'False\nNegatives', 'True\nPositives']
        error_counts = [tn, fp, fn, tp]
        colors = ['lightgreen', 'orange', 'red', 'blue']
        
        bars = ax4.bar(error_types, error_counts, color=colors, alpha=0.7)
        ax4.set_ylabel('Count')
        ax4.set_title('Prediction Breakdown', fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar, count in zip(bars, error_counts):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 1,
                    f'{count}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('performance_summary.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Performance summary saved as 'performance_summary.png'")
    
    def generate_performance_report(self):
        """Generate a comprehensive performance report"""
        print("\n" + "="*80)
        print("COMPREHENSIVE SPAM DETECTION MODEL PERFORMANCE REPORT")
        print("="*80)
        
        # Load and evaluate model
        self.load_and_evaluate_model()
        
        # Create performance table
        df_metrics, df_cm = self.create_performance_table()
        
        # Generate all visualizations
        print(f"\n{'-'*60}")
        print("GENERATING VISUALIZATIONS...")
        print(f"{'-'*60}")
        
        self.plot_class_distribution()
        self.plot_confusion_matrix()
        roc_auc = self.plot_roc_curve()
        pr_auc = self.plot_precision_recall_curve()
        top_features, top_scores = self.plot_feature_importance()
        self.plot_performance_summary()
        
        # Summary statistics
        print(f"\n{'-'*60}")
        print("SUMMARY STATISTICS")
        print(f"{'-'*60}")
        print(f"Total test samples: {len(self.y_test)}")
        print(f"Spam samples: {sum(self.y_test == 'spam')} ({sum(self.y_test == 'spam')/len(self.y_test)*100:.1f}%)")
        print(f"Ham samples: {sum(self.y_test == 'ham')} ({sum(self.y_test == 'ham')/len(self.y_test)*100:.1f}%)")
        print(f"ROC AUC Score: {roc_auc:.4f}")
        print(f"Precision-Recall AUC: {pr_auc:.4f}")
        
        print(f"\n{'-'*60}")
        print("TOP 5 SPAM INDICATORS")
        print(f"{'-'*60}")
        for i, (feature, score) in enumerate(zip(top_features[-5:], top_scores[-5:]), 1):
            print(f"{i}. '{feature}' (score: {score:.3f})")
        
        print(f"\n{'-'*60}")
        print("FILES GENERATED")
        print(f"{'-'*60}")
        files = [
            'confusion_matrix.png',
            'roc_curve.png', 
            'precision_recall_curve.png',
            'feature_importance.png',
            'class_distribution.png',
            'performance_summary.png'
        ]
        
        for file in files:
            print(f"✅ {file}")
        
        print(f"\n{'='*80}")
        print("PERFORMANCE REPORT COMPLETE!")
        print("="*80)
        
        return {
            'metrics': df_metrics,
            'confusion_matrix_breakdown': df_cm,
            'roc_auc': roc_auc,
            'pr_auc': pr_auc,
            'top_features': list(zip(top_features, top_scores))
        }

def main():
    """Main function to run performance visualization"""
    visualizer = PerformanceVisualizer()
    report = visualizer.generate_performance_report()
    return report

if __name__ == "__main__":
    main()
