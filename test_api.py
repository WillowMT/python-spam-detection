import requests
import json
import time
from typing import Dict, Any

class APITester:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        
    def test_connection(self) -> bool:
        """Test if the API is running"""
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            return response.status_code == 200
        except requests.exceptions.RequestException:
            return False
    
    def test_root_endpoint(self) -> Dict[str, Any]:
        """Test the root endpoint"""
        print("Testing root endpoint...")
        try:
            response = requests.get(f"{self.base_url}/")
            result = {
                "status_code": response.status_code,
                "response": response.json() if response.status_code == 200 else response.text
            }
            print(f"✅ Root endpoint: {result['status_code']}")
            return result
        except Exception as e:
            print(f"❌ Root endpoint failed: {e}")
            return {"error": str(e)}
    
    def test_health_endpoint(self) -> Dict[str, Any]:
        """Test the health check endpoint"""
        print("Testing health endpoint...")
        try:
            response = requests.get(f"{self.base_url}/health")
            result = {
                "status_code": response.status_code,
                "response": response.json() if response.status_code == 200 else response.text
            }
            print(f"✅ Health endpoint: {result['status_code']}")
            return result
        except Exception as e:
            print(f"❌ Health endpoint failed: {e}")
            return {"error": str(e)}
    
    def test_model_info(self) -> Dict[str, Any]:
        """Test the model info endpoint"""
        print("Testing model info endpoint...")
        try:
            response = requests.get(f"{self.base_url}/model/info")
            result = {
                "status_code": response.status_code,
                "response": response.json() if response.status_code == 200 else response.text
            }
            print(f"✅ Model info: {result['status_code']}")
            return result
        except Exception as e:
            print(f"❌ Model info failed: {e}")
            return {"error": str(e)}
    
    def test_prediction(self, message: str) -> Dict[str, Any]:
        """Test spam prediction"""
        print(f"Testing prediction for: '{message[:50]}{'...' if len(message) > 50 else ''}'")
        try:
            payload = {"message": message}
            response = requests.post(
                f"{self.base_url}/predict",
                json=payload,
                headers={"Content-Type": "application/json"}
            )
            
            result = {
                "status_code": response.status_code,
                "response": response.json() if response.status_code == 200 else response.text
            }
            
            if response.status_code == 200:
                pred = result['response']
                print(f"✅ Prediction: {pred['prediction'].upper()} (confidence: {pred['confidence']:.3f})")
            else:
                print(f"❌ Prediction failed: {result['status_code']}")
            
            return result
        except Exception as e:
            print(f"❌ Prediction failed: {e}")
            return {"error": str(e)}
    
    def test_training(self) -> Dict[str, Any]:
        """Test model retraining"""
        print("Testing model retraining...")
        try:
            response = requests.post(f"{self.base_url}/train")
            result = {
                "status_code": response.status_code,
                "response": response.json() if response.status_code == 200 else response.text
            }
            
            if response.status_code == 200:
                train_result = result['response']
                print(f"✅ Training completed: {train_result['accuracy']:.4f} accuracy")
            else:
                print(f"❌ Training failed: {result['status_code']}")
            
            return result
        except Exception as e:
            print(f"❌ Training failed: {e}")
            return {"error": str(e)}
    
    def run_comprehensive_test(self):
        """Run all API tests"""
        print("="*60)
        print("SPAM DETECTION API - COMPREHENSIVE TEST")
        print("="*60)
        
        # Check if API is running
        if not self.test_connection():
            print("❌ API is not running. Please start the server with:")
            print("   python api.py")
            print("   or")
            print("   uvicorn api:app --reload")
            return
        
        print("✅ API is running\n")
        
        # Test all endpoints
        results = {}
        
        # 1. Root endpoint
        results['root'] = self.test_root_endpoint()
        print()
        
        # 2. Health check
        results['health'] = self.test_health_endpoint()
        print()
        
        # 3. Model info
        results['model_info'] = self.test_model_info()
        print()
        
        # 4. Test predictions with various messages
        test_messages = [
            # Spam messages
            "FREE! Win a £1000 cash prize! Text WIN to 12345 now!",
            "URGENT! You have won a lottery! Call 09001234567 to claim your prize!",
            "Congratulations! You've been selected for a special offer. Click here now!",
            
            # Ham messages
            "Hey, how are you doing? Want to grab lunch tomorrow?",
            "Thanks for the meeting today. I'll send you the documents by email.",
            "Can you pick up some milk on your way home? Thanks!",
            
            # Edge cases
            "",  # Empty message
            "a",  # Very short message
            "This is a normal message with some numbers 123 and symbols !@#"
        ]
        
        results['predictions'] = []
        for message in test_messages:
            if message == "":
                print("Testing empty message...")
            result = self.test_prediction(message)
            results['predictions'].append({
                'message': message,
                'result': result
            })
            print()
        
        # 5. Test training (optional - takes time)
        print("Would you like to test model retraining? (This may take a few minutes)")
        # For automated testing, we'll skip this
        # results['training'] = self.test_training()
        
        print("="*60)
        print("TEST SUMMARY")
        print("="*60)
        
        # Summary
        total_tests = len([r for r in results['predictions'] if 'error' not in r['result']])
        successful_predictions = len([r for r in results['predictions'] 
                                    if r['result'].get('status_code') == 200])
        
        print(f"Root endpoint: {'✅' if results['root'].get('status_code') == 200 else '❌'}")
        print(f"Health check: {'✅' if results['health'].get('status_code') == 200 else '❌'}")
        print(f"Model info: {'✅' if results['model_info'].get('status_code') == 200 else '❌'}")
        print(f"Predictions: {successful_predictions}/{total_tests} successful")
        
        return results

def main():
    """Main testing function"""
    tester = APITester()
    
    # Run comprehensive test
    results = tester.run_comprehensive_test()
    
    # Save results to file
    with open('test_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\nDetailed test results saved to 'test_results.json'")

if __name__ == "__main__":
    main()
