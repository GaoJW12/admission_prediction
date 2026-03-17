"""
项目三主程序
完整的训练、评估、预测流程
"""

import os
import sys
import argparse
from datetime import datetime

from config import Config
from data_processor import DataProcessor
from model import AdmissionPredictor
from trainer import Trainer
from evaluator import ModelEvaluator, TrainingVisualizer
from predictor import AdmissionPredictor


def train_model():
    """训练模型"""
    print("=" * 80)
    print("项目三：基于 PyTorch 的复试结果预测模型 - 训练模式")
    print("=" * 80)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 1. 数据预处理
    print("\n【步骤 1】数据预处理")
    print("-" * 80)
    processor = DataProcessor()
    df = processor.load_data()
    processed_df = processor.engineer_features(df)
    train_dataset, val_dataset, test_dataset = processor.split_data()
    train_loader, val_loader, test_loader = processor.create_data_loaders(
        train_dataset, val_dataset, test_dataset
    )
    
    # 2. 创建模型
    print("\n【步骤 2】创建模型")
    print("-" * 80)
    model = AdmissionPredictor(
        input_dim=Config.INPUT_DIM,
        hidden_dims=Config.HIDDEN_DIMS,
        dropout_rate=Config.DROPOUT_RATE
    )
    print(f"模型架构:\n{model}")
    print(f"模型参数总数: {model.get_num_params()}")
    print(f"可训练参数: {model.get_num_trainable_params()}")
    
    # 3. 训练模型
    print("\n【步骤 3】训练模型")
    print("-" * 80)
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=Config.DEVICE
    )
    
    # 显示训练器摘要
    summary = trainer.get_model_summary()
    print(f"\n训练摘要:")
    for key, value in summary.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    
    # 开始训练
    history = trainer.train(num_epochs=Config.NUM_EPOCHS)
    
    # 4. 生成训练过程可视化
    print("\n【步骤 4】生成训练过程可视化")
    print("-" * 80)
    visualizer = TrainingVisualizer()
    visualizer.plot_training_history(history)
    
    # 5. 模型评估
    print("\n【步骤 5】模型评估")
    print("-" * 80)
    evaluator = ModelEvaluator(model, device=Config.DEVICE)
    metrics = evaluator.evaluate(test_loader)
    
    print("\n" + "=" * 80)
    print("训练完成！")
    print("=" * 80)
    print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\n模型保存位置: {Config.BEST_MODEL_PATH}")
    print(f"评估图表位置: {Config.CHARTS_DIR}")
    print(f"训练日志位置: {Config.LOGS_DIR}")
    print("=" * 80)
    
    return model, history, metrics


def evaluate_model(model):
    """评估模型"""
    print("\n" + "=" * 80)
    print("模型评估模式")
    print("=" * 80)
    
    # 加载数据
    processor = DataProcessor()
    df = processor.load_data()
    processed_df = processor.engineer_features(df)
    train_dataset, val_dataset, test_dataset = processor.split_data()
    train_loader, val_loader, test_loader = processor.create_data_loaders(
        train_dataset, val_dataset, test_dataset
    )
    
    # 评估
    evaluator = ModelEvaluator(model, device=Config.DEVICE)
    metrics = evaluator.evaluate(test_loader)
    
    return metrics


def predict_demo():
    """预测演示"""
    print("\n" + "=" * 80)
    print("预测演示模式")
    print("=" * 80)
    
    # 创建预测器
    predictor = AdmissionPredictor()
    
    # 演示 1：单个预测
    print("\n【演示 1】单个预测")
    print("-" * 80)
    print("场景：考生分数 320 分，想报考宁夏大学计算机科学与技术专业")
    result = predictor.predict_probability(
        student_score=320,
        school='宁夏大学',
        major='计算机科学与技术'
    )
    predictor.print_prediction(result)
    
    # 演示 2：批量预测
    print("\n【演示 2】批量预测")
    print("-" * 80)
    print("场景：比较不同分数段的通过率")
    scores = [295, 305, 315, 325, 335]
    batch_results = predictor.predict_batch(
        student_scores=scores,
        school='宁夏大学',
        major='计算机科学与技术'
    )
    print(f"\n{'分数':<8} {'分数线':<10} {'通过概率':<12} {'评级'}")
    print("-" * 50)
    for res in batch_results:
        diff = res.student_score - res.score_line
        if res.pass_probability >= 0.8:
            rating = "优秀 ✓"
        elif res.pass_probability >= 0.6:
            rating = "良好"
        elif res.pass_probability >= 0.5:
            rating = "中等"
        else:
            rating = "较低 ✗"
        print(f"{res.student_score:<8} {res.score_line:<10} "
              f"{res.pass_probability:<12.1%} {rating}")
    
    # 演示 3：智能推荐
    print("\n【演示 3】智能推荐")
    print("-" * 80)
    
    print("\n场景 1：考生分数 310 分，推荐所有学校（平衡型）")
    recommendations = predictor.recommend_majors(
        student_score=310,
        school=None,
        top_n=5,
        strategy='balanced'
    )
    predictor.print_recommendations(recommendations)
    
    print("\n场景 2：考生分数 330 分，推荐宁夏大学专业（保守型）")
    recommendations = predictor.recommend_majors(
        student_score=330,
        school='宁夏大学',
        top_n=5,
        strategy='conservative'
    )
    predictor.print_recommendations(recommendations)
    
    print("\n场景 3：考生分数 340 分，推荐所有学校（激进型）")
    recommendations = predictor.recommend_majors(
        student_score=340,
        school=None,
        top_n=5,
        strategy='aggressive'
    )
    predictor.print_recommendations(recommendations)
    
    # 演示 4：交互式预测
    print("\n【演示 4】交互式预测（可选）")
    print("-" * 80)
    print("输入 'q' 退出交互模式\n")
    
    while True:
        try:
            user_input = input("请输入考生分数 (或输入 'q' 退出): ").strip()
            if user_input.lower() == 'q':
                break
            
            score = float(user_input)
            if score < Config.SCORE_MIN or score > Config.SCORE_MAX:
                print(f"分数应在 {Config.SCORE_MIN}-{Config.SCORE_MAX} 之间")
                continue
            
            # 推荐前 3 个专业
            recommendations = predictor.recommend_majors(
                student_score=score,
                school=None,
                top_n=3,
                strategy='balanced'
            )
            predictor.print_recommendations(recommendations)
            
        except ValueError:
            print("请输入有效的数字")
        except KeyboardInterrupt:
            print("\n\n退出交互模式")
            break
        except Exception as e:
            print(f"错误: {e}")
            break


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='研究生录取预测系统')
    parser.add_argument('--mode', type=str, default='train',
                       choices=['train', 'evaluate', 'predict', 'demo'],
                       help='运行模式: train(训练), evaluate(评估), predict(预测), demo(演示)')
    parser.add_argument('--model_path', type=str, default=None,
                       help='模型路径（用于预测和评估）')
    
    args = parser.parse_args()
    
    # 显示配置
    Config.display_config()
    
    if args.mode == 'train':
        # 训练模式
        model, history, metrics = train_model()
        
    elif args.mode == 'evaluate':
        # 评估模式
        if args.model_path:
            config = Config()
            config.BEST_MODEL_PATH = args.model_path
        
        model = AdmissionPredictor()
        # 加载模型权重
        checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=Config.DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        metrics = evaluate_model(model)
        
    elif args.mode == 'predict':
        # 预测模式
        if args.model_path:
            Config.BEST_MODEL_PATH = args.model_path
        
        predict_demo()
        
    elif args.mode == 'demo':
        # 演示模式（完整流程）
        print("\n" + "=" * 80)
        print("完整演示模式：训练 -> 评估 -> 预测")
        print("=" * 80)
        
        # 训练
        model, history, metrics = train_model()
        
        # 暂停
        input("\n按 Enter 继续...")
        
        # 预测演示
        predict_demo()
    
    print("\n" + "=" * 80)
    print("程序执行完成！")
    print("=" * 80)


if __name__ == '__main__':
    import torch
    
    main()
