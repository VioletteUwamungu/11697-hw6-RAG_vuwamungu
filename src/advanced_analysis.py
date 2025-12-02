import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re
import os
import json

def load_all_results(evaluation_dir='output/evaluation'):
    """Load all evaluation results"""
    results = {}
    
    # Find all eval files
    for file in os.listdir(evaluation_dir):
        if file.endswith('_eval.tsv'):
            system_name = file.replace('_eval.tsv', '')
            eval_path = os.path.join(evaluation_dir, file)
            
            try:
                with open(eval_path, 'r') as f:
                    llm_score, f1_score = map(float, f.read().strip().split('\t'))
                    results[system_name] = {
                        'llm_score': llm_score,
                        'f1_score': f1_score,
                        'eval_file': eval_path
                    }
            except Exception as e:
                print(f"Error loading {file}: {e}")
    
    return results

def load_detailed_results(evaluation_dir='output/evaluation'):
    """Load all detailed results"""
    detailed_results = {}
    
    for file in os.listdir(evaluation_dir):
        if file.endswith('_detailed.csv'):
            system_name = file.replace('_detailed.csv', '')
            detailed_path = os.path.join(evaluation_dir, file)
            
            try:
                df = pd.read_csv(detailed_path)
                detailed_results[system_name] = df
            except Exception as e:
                print(f"Error loading {file}: {e}")
    
    return detailed_results

def load_question_types():
    """Load question types from original question.tsv file"""
    try:
        questions_df = pd.read_csv('data/question.tsv', sep='\t', header=0)
        # Create mapping from question text to question type
        question_type_map = {}
        for _, row in questions_df.iterrows():
            question_type_map[row['question']] = row['question_type']
        return question_type_map
    except Exception as e:
        print(f"Warning: Could not load question types: {e}")
        return {}

def categorize_question_type_fallback(question_text):
    """Fallback categorization if question_type column is missing"""
    question_lower = question_text.lower()
    
    # Check for multiple choice patterns (options A, B, C, D)
    if any(pattern in question_lower for pattern in [' a)', ' b)', ' c)', ' d)', 'option a', 'option b']):
        return 'multiple_choice'
    
    # Check for list patterns
    if any(pattern in question_lower for pattern in [
        'list of', 'what are the', 'name the', 'which of the following',
        'key factors', 'key components', 'key elements', 'key improvements',
        'three key', 'three basic', 'three licensed', 'four ebola',
        'which countries', 'which organizations', 'which animal species',
        'which body fluids', 'which types of'
    ]):
        return 'list'
    
    # Default to factoid (everything else)
    return 'factoid'

def analyze_failure_patterns(detailed_results):
    """Analyze patterns in system failures across all systems"""
    all_analyses = {}
    
    # Load question types once
    question_type_map = load_question_types()
    
    for system_name, df in detailed_results.items():
        print(f"\n{'='*60}")
        print(f"FAILURE ANALYSIS FOR SYSTEM: {system_name}")
        print(f"{'='*60}")
        
        # Create score categories
        df['score_category'] = pd.cut(df['llm_score'], 
                                     bins=[0, 1.5, 2.5, 3.5, 4.5, 5.5],
                                     labels=['Very Poor (1)', 'Poor (2)', 'Partial (3)', 'Good (4)', 'Perfect (5)'])
        
        # Add question types to dataframe
        df['question_type'] = df['question'].apply(
            lambda q: question_type_map.get(q, categorize_question_type_fallback(q))
        )
        
        # Calculate answer length
        df['truth_length'] = df['ground_truth'].apply(lambda x: len(str(x).split()))
        df['pred_length'] = df['prediction'].apply(lambda x: len(str(x).split()))
        df['length_diff'] = df['pred_length'] - df['truth_length']
        
        # Analysis 1: Score distribution
        print("\n1. SCORE DISTRIBUTION:")
        score_dist = df['score_category'].value_counts().sort_index()
        print(score_dist)
        
        # Analysis 2: Performance by question type
        print("\n2. PERFORMANCE BY QUESTION TYPE:")
        type_performance = df.groupby('question_type')['llm_score'].agg(['mean', 'count']).round(3)
        print(type_performance)
        
        # Check if we have at least 20 of each required type (from assignment)
        required_types = ['multiple_choice', 'factoid', 'list']
        print("\n3. REQUIRED QUESTION TYPE COUNTS (need ≥20 each):")
        type_counts = {}
        for qtype in required_types:
            count = len(df[df['question_type'] == qtype]) if qtype in df['question_type'].values else 0
            type_counts[qtype] = count
            status = "✓" if count >= 20 else f"✗ (only {count})"
            print(f"  {qtype}: {status}")
        
        # Analysis 4: Answer length by question type
        print("\n4. ANSWER LENGTH ANALYSIS BY QUESTION TYPE:")
        length_by_type = df.groupby('question_type').agg({
            'truth_length': 'mean',
            'pred_length': 'mean',
            'length_diff': 'mean'
        }).round(1)
        print(length_by_type)
        
        # Analysis 5: Specific examples
        high_scores = df[df['llm_score'] >= 4].head(3)
        low_scores = df[df['llm_score'] <= 2].head(3)
        
        print("\n5. EXAMPLES OF HIGH SCORES (≥4):")
        for idx, row in high_scores.iterrows():
            print(f"\nQuestion: {row['question'][:80]}...")
            print(f"Type: {row['question_type']}")
            print(f"Truth: {row['ground_truth']}")
            print(f"Prediction: {row['prediction'][:80]}...")
            print(f"LLM Score: {row['llm_score']:.1f}, F1: {row['f1_score']:.3f}")
        
        print("\n6. EXAMPLES OF LOW SCORES (≤2):")
        for idx, row in low_scores.iterrows():
            print(f"\nQuestion: {row['question'][:80]}...")
            print(f"Type: {row['question_type']}")
            print(f"Truth: {row['ground_truth']}")
            print(f"Prediction: {row['prediction'][:80]}...")
            print(f"LLM Score: {row['llm_score']:.1f}, F1: {row['f1_score']:.3f}")
        
        # Store analysis for comparison
        all_analyses[system_name] = {
            'score_dist': score_dist,
            'type_performance': type_performance,
            'type_counts': type_counts,
            'avg_llm': df['llm_score'].mean(),
            'avg_f1': df['f1_score'].mean(),
            'dataframe': df
        }
    
    return all_analyses

def compare_systems_across_metrics(all_analyses):
    """Compare performance across all systems"""
    print(f"\n{'='*60}")
    print("SYSTEM COMPARISON ACROSS METRICS")
    print(f"{'='*60}")
    
    comparison_data = []
    for system_name, analysis in all_analyses.items():
        comparison_data.append({
            'System': system_name,
            'Avg LLM Score': analysis['avg_llm'],
            'Avg F1 Score': analysis['avg_f1'],
            'Retriever': 'None' if 'None' in system_name else system_name.split('.')[0],
            'Generator': system_name.split('.')[1] if '.' in system_name else 'N/A'
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    
    print("\nOverall Performance:")
    print(comparison_df.to_string(index=False))
    
    # Identify best performers
    best_llm = comparison_df.loc[comparison_df['Avg LLM Score'].idxmax()]
    best_f1 = comparison_df.loc[comparison_df['Avg F1 Score'].idxmax()]
    
    print(f"\nBest LLM Score: {best_llm['System']} ({best_llm['Avg LLM Score']:.3f})")
    print(f"Best F1 Score: {best_f1['System']} ({best_f1['Avg F1 Score']:.3f})")
    
    # Analyze retrieval impact
    rag_systems = comparison_df[~comparison_df['System'].str.contains('None')]
    no_retrieval = comparison_df[comparison_df['System'].str.contains('None')]
    
    if len(rag_systems) > 0 and len(no_retrieval) > 0:
        rag_avg_llm = rag_systems['Avg LLM Score'].mean()
        no_retrieval_avg_llm = no_retrieval['Avg LLM Score'].mean()
        
        print(f"\nRetrieval Impact Analysis:")
        print(f"  RAG systems (with retrieval): {rag_avg_llm:.3f} avg LLM")
        print(f"  No-retrieval systems: {no_retrieval_avg_llm:.3f} avg LLM")
        print(f"  Difference: {rag_avg_llm - no_retrieval_avg_llm:+.3f}")
        
        if rag_avg_llm > no_retrieval_avg_llm:
            print(f"  ✓ Retrieval HELPS (RAG better by {rag_avg_llm - no_retrieval_avg_llm:+.3f})")
        else:
            print(f"  ✗ Retrieval HURTS (RAG worse by {no_retrieval_avg_llm - rag_avg_llm:+.3f})")
    
    return comparison_df

def analyze_question_type_performance(all_analyses):
    """Analyze performance by question type across all systems"""
    print(f"\n{'='*60}")
    print("QUESTION TYPE PERFORMANCE ANALYSIS")
    print(f"{'='*60}")
    
    # Collect performance by type across all systems
    type_performance_all = {}
    required_types = ['multiple_choice', 'factoid', 'list']
    
    for system_name, analysis in all_analyses.items():
        df = analysis['dataframe']
        for qtype in required_types:
            if qtype in df['question_type'].values:
                type_df = df[df['question_type'] == qtype]
                if qtype not in type_performance_all:
                    type_performance_all[qtype] = []
                type_performance_all[qtype].append({
                    'system': system_name,
                    'avg_llm': type_df['llm_score'].mean(),
                    'avg_f1': type_df['f1_score'].mean(),
                    'count': len(type_df)
                })
    
    # Print analysis
    for qtype in required_types:
        if qtype in type_performance_all:
            performances = type_performance_all[qtype]
            print(f"\n{qtype.upper()} Questions:")
            
            # Find best and worst performing systems for this type
            best_system = max(performances, key=lambda x: x['avg_llm'])
            worst_system = min(performances, key=lambda x: x['avg_llm'])
            
            print(f"  Best: {best_system['system']} (LLM: {best_system['avg_llm']:.3f}, F1: {best_system['avg_f1']:.3f})")
            print(f"  Worst: {worst_system['system']} (LLM: {worst_system['avg_llm']:.3f}, F1: {worst_system['avg_f1']:.3f})")
            print(f"  Average across all systems: LLM: {np.mean([p['avg_llm'] for p in performances]):.3f}")
            print(f"  Sample size: {performances[0]['count']} questions per system")
    
    return type_performance_all

def generate_visualizations(all_analyses, comparison_df, type_performance_all, output_dir='output/analysis'):
    """Generate visualization plots"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot 1: System comparison bar chart
    plt.figure(figsize=(12, 6))
    
    x = np.arange(len(comparison_df))
    width = 0.35
    
    plt.bar(x - width/2, comparison_df['Avg LLM Score'], width, label='LLM Score', color='skyblue')
    plt.bar(x + width/2, comparison_df['Avg F1 Score'], width, label='F1 Score', color='lightcoral')
    
    plt.xlabel('System')
    plt.ylabel('Score')
    plt.title('System Performance Comparison')
    plt.xticks(x, comparison_df['System'], rotation=45, ha='right')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'system_comparison.png'), dpi=300)
    plt.close()
    
    # Plot 2: Performance by question type
    if type_performance_all:
        plt.figure(figsize=(10, 6))
        
        qtypes = list(type_performance_all.keys())
        systems = list(all_analyses.keys())
        
        # Prepare data
        data = {system: [] for system in systems}
        for qtype in qtypes:
            for perf in type_performance_all[qtype]:
                data[perf['system']].append(perf['avg_llm'])
        
        # Create grouped bar chart
        x = np.arange(len(qtypes))
        width = 0.15
        colors = plt.cm.Set3(np.linspace(0, 1, len(systems)))
        
        for i, system in enumerate(systems):
            if system in data and len(data[system]) == len(qtypes):
                plt.bar(x + i*width - width*(len(systems)-1)/2, data[system], 
                       width, label=system, color=colors[i])
        
        plt.xlabel('Question Type')
        plt.ylabel('Average LLM Score')
        plt.title('Performance by Question Type Across Systems')
        plt.xticks(x, [qtype.upper() for qtype in qtypes])
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'performance_by_type.png'), dpi=300)
        plt.close()
    
    print(f"\nVisualizations saved to: {output_dir}/")

def save_analysis_report(all_analyses, comparison_df, type_performance_all, output_dir='output/analysis'):
    """Save comprehensive analysis report"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if requirements are met
    requirements_met = True
    requirement_checks = {}
    
    for system_name, analysis in all_analyses.items():
        checks = {}
        for qtype, count in analysis['type_counts'].items():
            checks[qtype] = count >= 20
            if not checks[qtype]:
                requirements_met = False
        requirement_checks[system_name] = checks
    
    report = {
        'summary': {
            'total_systems_analyzed': len(all_analyses),
            'best_llm_system': comparison_df.loc[comparison_df['Avg LLM Score'].idxmax()]['System'],
            'best_f1_system': comparison_df.loc[comparison_df['Avg F1 Score'].idxmax()]['System'],
            'avg_llm_across_systems': comparison_df['Avg LLM Score'].mean(),
            'avg_f1_across_systems': comparison_df['Avg F1 Score'].mean(),
            'requirements_met': requirements_met,
            'requirement_checks': requirement_checks
        },
        'system_performance': comparison_df.to_dict('records'),
        'key_findings': []
    }
    
    # Add key findings
    if 'None' in comparison_df['System'].values:
        rag_avg = comparison_df[~comparison_df['System'].str.contains('None')]['Avg LLM Score'].mean()
        none_avg = comparison_df[comparison_df['System'].str.contains('None')]['Avg LLM Score'].mean()
        report['key_findings'].append({
            'finding': 'Retrieval Impact',
            'description': f'RAG systems (with retrieval) average LLM score: {rag_avg:.3f}, No-retrieval systems: {none_avg:.3f}',
            'difference': rag_avg - none_avg,
            'conclusion': 'Retrieval helps' if rag_avg > none_avg else 'Retrieval hurts'
        })
    
    # Add question type findings
    for qtype in ['multiple_choice', 'factoid', 'list']:
        if qtype in type_performance_all:
            performances = type_performance_all[qtype]
            avg_llm = np.mean([p['avg_llm'] for p in performances])
            best_system = max(performances, key=lambda x: x['avg_llm'])['system']
            report['key_findings'].append({
                'finding': f'{qtype.replace("_", " ").title()} Performance',
                'description': f'Average LLM score for {qtype} questions: {avg_llm:.3f}',
                'best_system': best_system,
                'avg_score': avg_llm
            })
    
    # Save report
    report_path = os.path.join(output_dir, 'analysis_report.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    # Also save as CSV for easy viewing
    comparison_df.to_csv(os.path.join(output_dir, 'system_comparison.csv'), index=False)
    
    # Save question type analysis
    type_analysis_data = []
    for qtype, performances in type_performance_all.items():
        for perf in performances:
            type_analysis_data.append({
                'question_type': qtype,
                'system': perf['system'],
                'avg_llm': perf['avg_llm'],
                'avg_f1': perf['avg_f1'],
                'count': perf['count']
            })
    
    if type_analysis_data:
        type_analysis_df = pd.DataFrame(type_analysis_data)
        type_analysis_df.to_csv(os.path.join(output_dir, 'type_analysis.csv'), index=False)
    
    print(f"Analysis report saved to: {report_path}")
    return report_path

def main():
    parser = argparse.ArgumentParser(description='Advanced analysis of RAG system performance')
    parser.add_argument('--evaluation_dir', default='output/evaluation', help='Directory with evaluation results')
    parser.add_argument('--output_dir', default='output/analysis', help='Output directory for analysis results')
    
    args = parser.parse_args()
    
    print(f"{'='*60}")
    print("ADVANCED RAG SYSTEM ANALYSIS (WITH QUESTION TYPE ANALYSIS)")
    print(f"{'='*60}")
    
    # Step 1: Load all results
    print("\nLoading evaluation results...")
    results = load_all_results(args.evaluation_dir)
    detailed_results = load_detailed_results(args.evaluation_dir)
    
    if not results:
        print("No evaluation results found!")
        return
    
    print(f"Loaded results for {len(results)} systems: {list(results.keys())}")
    
    # Step 2: Analyze failure patterns with question types
    all_analyses = analyze_failure_patterns(detailed_results)
    
    # Step 3: Compare systems
    comparison_df = compare_systems_across_metrics(all_analyses)
    
    # Step 4: Analyze question type performance
    type_performance_all = analyze_question_type_performance(all_analyses)
    
    # Step 5: Generate visualizations
    generate_visualizations(all_analyses, comparison_df, type_performance_all, args.output_dir)
    
    # Step 6: Save comprehensive report
    report_path = save_analysis_report(all_analyses, comparison_df, type_performance_all, args.output_dir)
    
    print(f"\n{'='*60}")
    print("ANALYSIS COMPLETE!")
    print(f"{'='*60}")
    print(f"Key outputs generated in: {args.output_dir}/")
    print("1. system_comparison.png - Performance comparison chart")
    print("2. performance_by_type.png - Performance by question type")
    print("3. analysis_report.json - Comprehensive analysis report")
    print("4. system_comparison.csv - System performance data")
    print("5. type_analysis.csv - Question type analysis data")
    print(f"\nUse these findings for your Part 6 report!")

if __name__ == "__main__":
    main()