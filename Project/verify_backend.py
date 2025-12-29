import sys
import os

# Ensure we are in the Project directory
project_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(project_dir)

try:
    print("Attempting to import app...")
    from app import app
    print("SUCCESS: app imported successfully.")
    
    print("Checking routes...")
    with app.test_client() as client:
        # Check if home route returns 200
        response = client.get('/')
        if response.status_code == 200:
            print("SUCCESS: Home route accessible.")
        else:
            print(f"FAILURE: Home route returned {response.status_code}")
            
    print("Verification Complete.")
except Exception as e:
    print(f"FAILURE: {e}")
    sys.exit(1)
