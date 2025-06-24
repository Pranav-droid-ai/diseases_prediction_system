# -*- coding: utf-8 -*-
"""Disease Prediction System with Cuckoo Search Optimization"""

import pandas as pd
import numpy as np
from time import sleep
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import random
import math

def print_with_delay(text, delay=0.03):
    """Print text with a typewriter effect"""
    for char in text:
        print(char, end='', flush=True)
        sleep(delay)
    print()

def display_header():
    print("\n" + "="*80)
    print_with_delay("🏥 Welcome to the Disease Prediction System with Cuckoo Search 🏥")
    print("="*80 + "\n")

def display_available_diseases(df):
    print_with_delay("\n📋 List of Diseases We Can Predict:")
    print("-" * 50)
    unique_diseases = df['prognosis'].unique()
    for i, disease in enumerate(sorted(unique_diseases), 1):
        print(f"{i:3d}. {disease}")
        if i % 5 == 0:
            sleep(0.5)

def display_common_symptoms(df):
    print_with_delay("\n🔍 Most Common Symptoms in Our Database:")
    print("-" * 50)
    symptom_cols = df.columns[:-1]
    symptom_freq = df[symptom_cols].sum().sort_values(ascending=False)
    for i, (symptom, count) in enumerate(symptom_freq.head(10).items(), 1):
        percentage = (count / len(df)) * 100
        print(f"{i:2d}. {symptom.replace('_', ' ').title():30s}: {percentage:.1f}%")
        sleep(0.1)

class CuckooSearch:
    def __init__(self, n_nests=25, pa=0.25, beta=1.5, n_iterations=100):
        self.n_nests = n_nests
        self.pa = pa
        self.beta = beta
        self.n_iterations = n_iterations
        
    def levy_flight(self, size):
        """Generate step size using Levy flight"""
        sigma = (math.gamma(1 + self.beta) * math.sin(math.pi * self.beta / 2) / 
                (math.gamma((1 + self.beta) / 2) * self.beta * 2 ** ((self.beta - 1) / 2))) ** (1 / self.beta)
        u = np.random.normal(0, sigma, size)
        v = np.random.normal(0, 1, size)
        step = u / (abs(v) ** (1 / self.beta))
        return step

    def get_random_nest(self, nests):
        """Get a random nest different from the current one"""
        idx = random.randint(0, len(nests) - 1)
        return nests[idx]

    def optimize(self, X, y, n_features):
        """Optimize feature selection using Cuckoo Search"""
        # Initialize nests (feature subsets)
        nests = []
        for _ in range(self.n_nests):
            nest = np.random.choice([0, 1], size=n_features, p=[0.7, 0.3])
            nests.append(nest)
        
        best_nest = None
        best_fitness = float('-inf')
        
        print("Optimization Progress:")
        for iteration in range(self.n_iterations):
            # Generate new solution (cuckoo) using Levy flight
            for i in range(len(nests)):
                step = self.levy_flight(n_features)
                new_nest = nests[i] + step
                new_nest = np.clip(new_nest, 0, 1)
                new_nest = np.round(new_nest).astype(int)
                
                # Evaluate fitness
                fitness = self.evaluate_fitness(new_nest, X, y)
                
                # Choose a random nest
                j = random.randint(0, len(nests) - 1)
                if fitness > self.evaluate_fitness(nests[j], X, y):
                    nests[j] = new_nest
                
                # Update best solution
                if fitness > best_fitness:
                    best_fitness = fitness
                    best_nest = new_nest
            
            # Abandon worse nests and build new ones
            for i in range(len(nests)):
                if random.random() < self.pa:
                    nests[i] = np.random.choice([0, 1], size=n_features, p=[0.7, 0.3])
            
            # Print progress
            if (iteration + 1) % 10 == 0:
                print(f"  Iteration {iteration + 1}/{self.n_iterations} - Best fitness: {best_fitness:.4f}")
        
        return best_nest

    def evaluate_fitness(self, nest, X, y):
        """Evaluate fitness of a feature subset"""
        selected_features = X[:, nest == 1]
        if selected_features.shape[1] == 0:
            return float('-inf')
        
        X_train, X_test, y_train, y_test = train_test_split(selected_features, y, test_size=0.2, random_state=42)
        model = MultinomialNB()
        model.fit(X_train, y_train)
        return accuracy_score(y_test, model.predict(X_test))

def train_model_with_cuckoo(df):
    """Train model using Cuckoo Search for feature selection"""
    X = df.iloc[:, :-1].values
    y = df['prognosis'].values
    
    print_with_delay("\n🦜 Running Cuckoo Search for feature optimization...")
    cuckoo = CuckooSearch(n_iterations=50)  # Reduced iterations for faster execution
    best_features = cuckoo.optimize(X, y, X.shape[1])
    
    selected_count = sum(best_features)
    total_features = X.shape[1]
    print_with_delay(f"✅ Selected {selected_count} most relevant symptoms out of {total_features}")
    print_with_delay(f"   Feature reduction: {((total_features - selected_count) / total_features * 100):.1f}%")
    
    # Train final model with selected features
    X_selected = X[:, best_features == 1]
    X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.2, random_state=42)
    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    # Calculate and display accuracy
    accuracy = accuracy_score(y_test, model.predict(X_test))
    print_with_delay(f"   Model accuracy: {accuracy*100:.1f}%")
    
    return model, best_features, df.columns[:-1][best_features == 1]

def get_user_symptoms(available_symptoms):
    """Get symptoms input from user"""
    print("\n" + "="*80)
    print_with_delay("🤒 Please enter your symptoms (one per line).")
    print_with_delay("Type 'done' when finished or 'list' to see available symptoms.")
    print("="*80 + "\n")
    
    symptoms = []
    while True:
        symptom = input("Enter symptom: ").strip().lower()
        if symptom == 'done':
            break
        elif symptom == 'list':
            print("\nAvailable symptoms:")
            for i, sym in enumerate(available_symptoms, 1):
                print(f"{i:3d}. {sym.replace('_', ' ').title()}")
            print()
            continue
        
        matching_symptoms = [s for s in available_symptoms if symptom in s.replace('_', ' ').lower()]
        if matching_symptoms:
            if len(matching_symptoms) == 1:
                symptoms.append(matching_symptoms[0])
                print(f"✅ Added: {matching_symptoms[0].replace('_', ' ').title()}")
            else:
                print("\nMultiple matching symptoms found:")
                for i, sym in enumerate(matching_symptoms, 1):
                    print(f"{i}. {sym.replace('_', ' ').title()}")
                choice = input("Enter the number of the correct symptom: ")
                try:
                    symptoms.append(matching_symptoms[int(choice)-1])
                    print(f"✅ Added: {matching_symptoms[int(choice)-1].replace('_', ' ').title()}")
                except:
                    print("❌ Invalid choice. Please try again.")
        else:
            print("❌ Symptom not found. Type 'list' to see available symptoms.")
    
    return symptoms

def predict_disease(model, symptoms, available_symptoms, best_features, all_features):
    """Predict disease based on symptoms using optimized features"""
    # Create input vector
    input_vector = np.zeros(len(all_features))
    for symptom in symptoms:
        if symptom in all_features:
            input_vector[all_features.get_loc(symptom)] = 1
    
    # Use only selected features
    input_vector = input_vector[best_features == 1]
    
    # Make prediction
    prediction = model.predict([input_vector])[0]
    probabilities = model.predict_proba([input_vector])[0]
    top_diseases = sorted(zip(model.classes_, probabilities), key=lambda x: x[1], reverse=True)[:3]
    
    return prediction, top_diseases

def main():
    try:
        display_header()
        print_with_delay("Loading the medical database... Please wait...")
        df = pd.read_csv('Training.csv')
        print_with_delay("✅ Database loaded successfully!")
        
        # Train the model with Cuckoo Search optimization
        model, best_features, selected_symptoms = train_model_with_cuckoo(df)
        print_with_delay("✅ Model trained successfully with optimized features!")
        
        while True:
            print("\n" + "="*80)
            print("1. Get disease prediction")
            print("2. View available diseases")
            print("3. View selected symptoms (optimized)")
            print("4. Exit")
            print("="*80)
            
            choice = input("\nEnter your choice (1-4): ")
            
            if choice == '1':
                symptoms = get_user_symptoms(selected_symptoms)
                if symptoms:
                    prediction, top_diseases = predict_disease(model, symptoms, selected_symptoms, best_features, df.columns[:-1])
                    print("\n" + "="*80)
                    print_with_delay("🔍 Diagnosis Results:")
                    print("-" * 50)
                    print(f"Most likely disease: {prediction}")
                    print("\nTop 3 possible diseases:")
                    for disease, prob in top_diseases:
                        print(f"- {disease} ({prob*100:.1f}% probability)")
                    print("="*80)
                else:
                    print("❌ No symptoms entered. Please try again.")
            
            elif choice == '2':
                display_available_diseases(df)
            
            elif choice == '3':
                print("\nSelected Symptoms (Optimized by Cuckoo Search):")
                print("-" * 50)
                for i, symptom in enumerate(selected_symptoms, 1):
                    print(f"{i:3d}. {symptom.replace('_', ' ').title()}")
            
            elif choice == '4':
                print_with_delay("\n👋 Thank you for using the Disease Prediction System!")
                break
            
            else:
                print("❌ Invalid choice. Please try again.")
        
    except FileNotFoundError:
        print_with_delay("❌ Error: Training.csv file not found!")
        print_with_delay("Please make sure the file is in the same directory as this script.")
    except Exception as e:
        print_with_delay(f"❌ An error occurred: {str(e)}")

if __name__ == "__main__":
    main()

"""Hi there,

This is Just a Demo.

If you want Full Project code with Project Report.

Mail me now at vatshayan007@gmail.com
"""
