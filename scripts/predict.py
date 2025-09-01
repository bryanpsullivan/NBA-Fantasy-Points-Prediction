#!/usr/bin/env python3
"""
NBA ML Prediction Script
Make predictions with trained models
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import argparse
from nba_ml.core.nba_prediction import validate_prediction_setup, ModelRegistry, create_game_descriptor_template, predict_fantasy_points

if __name__ == "__main__":
    # Example usage after training
    
    # 1. Auto-discover all trained models
    ModelRegistry.auto_discover_models()
    
    # 2. Validate setup for your model
    model_key = "fantasywidget_12ab34_nba_fantasy_pts_fantasywidgetresult"  # Replace with your actual model key
    if validate_prediction_setup(model_key):
        print("🎉 Ready for predictions!")
    
    # 3. Make predictions for upcoming game
    game_descriptor = create_game_descriptor_template()
    
    # Customize for your specific game scenario
    game_descriptor.update({
        "standard_player_id": [1628369, 203999],  # Tatum, Dončić
        "standard_team_id": [1610612738, 1610612742],  # Celtics, Mavericks
        "standard_season": ["2024-25"],
        "standard_game_type": ["regular_season"],
        "is_home_game": [1, 0],  # Celtics home, Mavs away
        "standard_vs_team_id": [1610612742, 1610612738],
        "standard_general_splits_daysrest": ["2 Days Rest", "1 Days Rest"],
        "standard_age": [27.0, 25.0],
    })
    
    try:
        results = predict_fantasy_points(
            model_key=model_key,
            player_ids=[1628369, 203999],
            player_names=["Jayson Tatum", "Luka Dončić"],
            game_descriptor=game_descriptor
        )
        
        print("\n🎯 Fantasy Points Predictions:")
        for pid, result in results.items():
            print(f"   {result['name']}: {result['fantasy_points']:.2f}")
            
    except Exception as e:
        print(f"❌ Prediction failed: {e}")