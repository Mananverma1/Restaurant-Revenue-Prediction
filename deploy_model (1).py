#!/usr/bin/env python3
"""
Restaurant Revenue Prediction - Deployment Script
==================================================
This script provides a simple interface to use the trained model for predictions.
"""

import pickle
import pandas as pd
import numpy as np
from typing import Dict, Union

class RevenuePredictor:
    """Production-ready revenue prediction interface"""
    
    def __init__(self, model_path='best_revenue_model.pkl', scaler_path='revenue_scaler.pkl'):
        """
        Initialize the predictor with trained model and scaler
        
        Args:
            model_path: Path to the saved model pickle file
            scaler_path: Path to the saved scaler pickle file
        """
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        
        print("✅ Model and scaler loaded successfully!")
    
    def preprocess_input(self, restaurant_data: Dict) -> pd.DataFrame:
        """
        Preprocess input data for prediction
        
        Args:
            restaurant_data: Dictionary containing restaurant features
            
        Returns:
            Preprocessed DataFrame ready for prediction
        """
        # Extract basic features
        no_of_item = restaurant_data['no_of_items']
        order_placed = restaurant_data['orders_placed']
        franchise = 1 if restaurant_data['franchise'].lower() == 'yes' else 0
        category_encoded = restaurant_data.get('category_encoded', 0)
        city_encoded = restaurant_data.get('city_encoded', 0)
        
        # Engineer features (matching training pipeline)
        revenue_per_order_est = restaurant_data.get('avg_revenue_per_order', 1000000)
        revenue_per_item_est = restaurant_data.get('avg_revenue_per_item', 80000)
        
        df = pd.DataFrame({
            'No_Of_Item': [no_of_item],
            'Order_Placed': [order_placed],
            'Franchise_Encoded': [franchise],
            'Category_Encoded': [category_encoded],
            'City_Encoded': [city_encoded],
            'Revenue_Per_Order': [revenue_per_order_est],
            'Revenue_Per_Item': [revenue_per_item_est],
            'Orders_Per_Item': [order_placed / (no_of_item + 1)],
            'Log_Orders': [np.log1p(order_placed)],
            'Log_Items': [np.log1p(no_of_item)],
            'Orders_Squared': [order_placed ** 2],
            'Items_Squared': [no_of_item ** 2],
            'Orders_Items_Interaction': [order_placed * no_of_item]
        })
        
        return df
    
    def predict(self, restaurant_data: Union[Dict, pd.DataFrame]) -> float:
        """
        Predict revenue for a restaurant
        
        Args:
            restaurant_data: Dictionary or DataFrame with restaurant features
            
        Returns:
            Predicted revenue amount
        """
        if isinstance(restaurant_data, dict):
            df = self.preprocess_input(restaurant_data)
        else:
            df = restaurant_data
        
        # Scale features
        X_scaled = self.scaler.transform(df)
        
        # Predict
        prediction = self.model.predict(X_scaled)[0]
        
        return prediction
    
    def predict_batch(self, restaurants_df: pd.DataFrame) -> np.ndarray:
        """
        Predict revenue for multiple restaurants
        
        Args:
            restaurants_df: DataFrame with multiple restaurant features
            
        Returns:
            Array of predicted revenues
        """
        X_scaled = self.scaler.transform(restaurants_df)
        predictions = self.model.predict(X_scaled)
        
        return predictions
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance from the model
        
        Returns:
            DataFrame with features and their importance scores
        """
        feature_names = [
            'No_Of_Item', 'Order_Placed', 'Franchise_Encoded', 
            'Category_Encoded', 'City_Encoded', 'Revenue_Per_Order',
            'Revenue_Per_Item', 'Orders_Per_Item', 'Log_Orders',
            'Log_Items', 'Orders_Squared', 'Items_Squared',
            'Orders_Items_Interaction'
        ]
        
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': self.model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        return importance_df


def demo_predictions():
    """Demonstrate model usage with example predictions"""
    
    print("="*80)
    print("RESTAURANT REVENUE PREDICTION - DEMO")
    print("="*80)
    
    # Initialize predictor
    predictor = RevenuePredictor()
    
    # Example restaurants
    examples = [
        {
            'name': 'Small Mexican Restaurant',
            'no_of_items': 25,
            'orders_placed': 2.0,
            'franchise': 'No',
            'category_encoded': 3,
            'city_encoded': 1,
            'avg_revenue_per_order': 800000,
            'avg_revenue_per_item': 70000
        },
        {
            'name': 'Large Franchise Pizza Chain',
            'no_of_items': 60,
            'orders_placed': 5.5,
            'franchise': 'Yes',
            'category_encoded': 5,
            'city_encoded': 0,
            'avg_revenue_per_order': 1000000,
            'avg_revenue_per_item': 90000
        },
        {
            'name': 'Premium Steakhouse',
            'no_of_items': 40,
            'orders_placed': 3.5,
            'franchise': 'No',
            'category_encoded': 8,
            'city_encoded': 2,
            'avg_revenue_per_order': 1200000,
            'avg_revenue_per_item': 110000
        }
    ]
    
    # Make predictions
    print("\n📊 PREDICTIONS:")
    print("="*80)
    
    for example in examples:
        name = example.pop('name')
        prediction = predictor.predict(example)
        
        print(f"\n{name}")
        print(f"  Items: {example['no_of_items']}")
        print(f"  Orders (lacs): {example['orders_placed']}")
        print(f"  Franchise: {example['franchise']}")
        print(f"  📈 Predicted Revenue: ${prediction:,.2f}")
    
    # Show feature importance
    print("\n" + "="*80)
    print("📋 FEATURE IMPORTANCE:")
    print("="*80)
    importance = predictor.get_feature_importance()
    print(importance.to_string(index=False))
    
    print("\n" + "="*80)
    print("✅ Demo complete!")
    print("="*80)


def interactive_prediction():
    """Interactive mode for custom predictions"""
    
    print("\n🎯 INTERACTIVE PREDICTION MODE")
    print("="*80)
    
    predictor = RevenuePredictor()
    
    print("\nEnter restaurant details:")
    
    try:
        no_of_items = int(input("Number of menu items: "))
        orders_placed = float(input("Orders placed (in lacs): "))
        franchise = input("Franchise (Yes/No): ")
        
        restaurant_data = {
            'no_of_items': no_of_items,
            'orders_placed': orders_placed,
            'franchise': franchise,
            'category_encoded': 5,  # Default
            'city_encoded': 0,      # Default
            'avg_revenue_per_order': 1000000,  # Default estimate
            'avg_revenue_per_item': 85000      # Default estimate
        }
        
        prediction = predictor.predict(restaurant_data)
        
        print("\n" + "="*80)
        print(f"📈 Predicted Revenue: ${prediction:,.2f}")
        print("="*80)
        
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == '--interactive':
        interactive_prediction()
    else:
        demo_predictions()
