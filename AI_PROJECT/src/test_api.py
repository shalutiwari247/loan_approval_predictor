import requests
import json
import time

def test_prediction_api():
    url = "http://127.0.0.1:5000/predict"
    
    # Test cases: one likely approved, one likely rejected
    test_cases = [
        {
            "name": "Applicant A (Good Credit, High Income - Expected Approval)",
            "payload": {
                "Gender": "Male",
                "Married": "Yes",
                "Dependents": "1",
                "Education": "Graduate",
                "Self_Employed": "No",
                "ApplicantIncome": 8000,
                "CoapplicantIncome": 2000,
                "LoanAmount": 150,
                "Loan_Amount_Term": 360,
                "Credit_History": 1.0,
                "Property_Area": "Semiurban"
            }
        },
        {
            "name": "Applicant B (Bad Credit, Low Income - Expected Rejection)",
            "payload": {
                "Gender": "Female",
                "Married": "No",
                "Dependents": "0",
                "Education": "Not Graduate",
                "Self_Employed": "Yes",
                "ApplicantIncome": 2000,
                "CoapplicantIncome": 0,
                "LoanAmount": 300,
                "Loan_Amount_Term": 360,
                "Credit_History": 0.0,
                "Property_Area": "Rural"
            }
        }
    ]
    
    print("Sending requests to Flask API at http://127.0.0.1:5000/predict...")
    print("=" * 60)
    
    for case in test_cases:
        print(f"\nTest Case: {case['name']}")
        print("Payload:")
        print(json.dumps(case['payload'], indent=2))
        
        try:
            response = requests.post(url, json=case['payload'])
            print(f"Status Code: {response.status_code}")
            if response.status_code == 200:
                print("Response JSON:")
                print(json.dumps(response.json(), indent=2))
            else:
                print(f"Failed. Error: {response.text}")
        except requests.exceptions.ConnectionError:
            print("Error: Could not connect to the API. Make sure the Flask server is running at http://127.0.0.1:5000 (run `python src/predict.py`).")
            break
        except Exception as e:
            print(f"An error occurred: {e}")
            
    print("=" * 60)

if __name__ == "__main__":
    # Give a short warning that the server needs to be running
    test_prediction_api()
