
"""Test the saved password strength model."""

from backend import predict_strength

test_passwords = [
    "abc123",
    "BlueRiver!29",
    "correct horse battery staple",
    "password123",
    "Hello@2026"
]

print("\nPASSWORD STRENGTH CLASSIFIER TEST")
print("=" * 40)

for password in test_passwords:
    result = predict_strength(password)

    print("\nPassword:", password)
    print("Strength:", result["label"])
    print("Confidence:", str(result["confidence"]) + "%")
    print("All probabilities:", result["probabilities"])
    print("-" * 40)
