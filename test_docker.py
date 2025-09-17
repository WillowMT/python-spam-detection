import requests
import time
import json
import subprocess
import sys
from typing import Dict, Any

class DockerAPITester:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        
    def wait_for_service(self, max_wait: int = 60) -> bool:
        """Wait for the Docker service to be ready"""
        print(f"Waiting for service at {self.base_url} to be ready...")
        
        for i in range(max_wait):
            try:
                response = requests.get(f"{self.base_url}/health", timeout=5)
                if response.status_code == 200:
                    print(f"✅ Service is ready after {i+1} seconds")
                    return True
            except requests.exceptions.RequestException:
                pass
            
            if i < max_wait - 1:  # Don't sleep on the last iteration
                time.sleep(1)
                if (i + 1) % 10 == 0:
                    print(f"Still waiting... ({i+1}s)")
        
        print(f"❌ Service not ready after {max_wait} seconds")
        return False
    
    def test_docker_health(self) -> Dict[str, Any]:
        """Test Docker container health"""
        print("Testing Docker container health...")
        try:
            response = requests.get(f"{self.base_url}/health", timeout=10)
            result = {
                "status_code": response.status_code,
                "response": response.json() if response.status_code == 200 else response.text,
                "headers": dict(response.headers)
            }
            print(f"✅ Health check: {result['status_code']}")
            return result
        except Exception as e:
            print(f"❌ Health check failed: {e}")
            return {"error": str(e)}
    
    def test_docker_prediction(self, message: str) -> Dict[str, Any]:
        """Test prediction in Docker container"""
        print(f"Testing Docker prediction: '{message[:50]}{'...' if len(message) > 50 else ''}'")
        try:
            payload = {"message": message}
            response = requests.post(
                f"{self.base_url}/predict",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=30
            )
            
            result = {
                "status_code": response.status_code,
                "response": response.json() if response.status_code == 200 else response.text
            }
            
            if response.status_code == 200:
                pred = result['response']
                print(f"✅ Docker Prediction: {pred['prediction'].upper()} (confidence: {pred['confidence']:.3f})")
            else:
                print(f"❌ Docker Prediction failed: {result['status_code']}")
            
            return result
        except Exception as e:
            print(f"❌ Docker Prediction failed: {e}")
            return {"error": str(e)}
    
    def test_docker_model_info(self) -> Dict[str, Any]:
        """Test model info endpoint in Docker"""
        print("Testing Docker model info...")
        try:
            response = requests.get(f"{self.base_url}/model/info", timeout=10)
            result = {
                "status_code": response.status_code,
                "response": response.json() if response.status_code == 200 else response.text
            }
            print(f"✅ Model info: {result['status_code']}")
            return result
        except Exception as e:
            print(f"❌ Model info failed: {e}")
            return {"error": str(e)}
    
    def run_docker_tests(self):
        """Run comprehensive Docker tests"""
        print("="*70)
        print("DOCKER SPAM DETECTION API - COMPREHENSIVE TEST")
        print("="*70)
        
        # Wait for service to be ready
        if not self.wait_for_service():
            print("❌ Docker service is not responding. Check if container is running.")
            return False
        
        results = {}
        
        # Test health endpoint
        results['health'] = self.test_docker_health()
        print()
        
        # Test model info
        results['model_info'] = self.test_docker_model_info()
        print()
        
        # Test predictions with various messages
        test_messages = [
            "FREE! Win a £1000 cash prize! Text WIN to 12345 now!",
            "URGENT! You have won a lottery! Call now to claim!",
            "Hey, how are you doing? Want to grab lunch tomorrow?",
            "Thanks for the meeting today. See you next week.",
            "Congratulations! You've been selected for a special offer!",
            "Can you pick up some milk on your way home?"
        ]
        
        results['predictions'] = []
        for message in test_messages:
            result = self.test_docker_prediction(message)
            results['predictions'].append({
                'message': message,
                'result': result
            })
            print()
        
        # Test performance
        print("Testing Docker API performance...")
        start_time = time.time()
        for _ in range(5):
            self.test_docker_prediction("Test message for performance")
        end_time = time.time()
        avg_time = (end_time - start_time) / 5
        print(f"✅ Average response time: {avg_time:.3f}s per request")
        print()
        
        # Summary
        print("="*70)
        print("DOCKER TEST SUMMARY")
        print("="*70)
        
        successful_predictions = len([r for r in results['predictions'] 
                                    if r['result'].get('status_code') == 200])
        total_predictions = len(results['predictions'])
        
        print(f"Health check: {'✅' if results['health'].get('status_code') == 200 else '❌'}")
        print(f"Model info: {'✅' if results['model_info'].get('status_code') == 200 else '❌'}")
        print(f"Predictions: {successful_predictions}/{total_predictions} successful")
        print(f"Average response time: {avg_time:.3f}s")
        
        # Save results
        with open('docker_test_results.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\nDocker test results saved to 'docker_test_results.json'")
        
        return successful_predictions == total_predictions and results['health'].get('status_code') == 200

def check_docker_status():
    """Check if Docker is running and container exists"""
    try:
        # Check if Docker is running
        result = subprocess.run(['docker', 'info'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            print("❌ Docker is not running. Please start Docker Desktop.")
            return False
        
        # Check if container exists
        result = subprocess.run(['docker', 'ps', '-a', '--filter', 'name=spam-detector-api'], 
                              capture_output=True, text=True)
        if 'spam-detector-api' in result.stdout:
            print("✅ Docker container found")
            
            # Check if container is running
            result = subprocess.run(['docker', 'ps', '--filter', 'name=spam-detector-api'], 
                                  capture_output=True, text=True)
            if 'spam-detector-api' in result.stdout:
                print("✅ Docker container is running")
                return True
            else:
                print("⚠️  Docker container exists but is not running")
                return False
        else:
            print("⚠️  Docker container not found. You may need to build and run it first.")
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ Docker command timed out. Docker may not be responding.")
        return False
    except FileNotFoundError:
        print("❌ Docker command not found. Please install Docker.")
        return False
    except Exception as e:
        print(f"❌ Error checking Docker status: {e}")
        return False

def main():
    """Main Docker testing function"""
    print("Docker Spam Detection API Tester")
    print("=" * 40)
    
    # Check Docker status
    if not check_docker_status():
        print("\nTo build and run the Docker container:")
        print("  docker-compose up --build -d")
        print("  or")
        print("  docker build -t spam-detector .")
        print("  docker run -p 8000:8000 spam-detector")
        return False
    
    # Run tests
    tester = DockerAPITester()
    success = tester.run_docker_tests()
    
    if success:
        print("\n🎉 All Docker tests passed!")
    else:
        print("\n⚠️  Some Docker tests failed. Check the output above.")
    
    return success

if __name__ == "__main__":
    main()
