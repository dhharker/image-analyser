#!/usr/bin/env python3
"""
Test script for capitalized word filtering.
"""

import sys
import os

# Add the app directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'app'))

def test_filter():
    """Test the capitalized word filtering function."""
    try:
        from analyses.semantic_categorizer.analyser import _filter_capitalized_words
        
        # Test cases
        test_cases = [
            ("Indian elephant", "elephant"),
            ("Burkina Faso elephant", "elephant"),
            ("Côte d'Ivoire elephant", "elephant"),
            ("African elephant", "elephant"),
            ("Asian elephant", "elephant"),
            ("Steam locomotive", "locomotive"),
            ("Diesel engine", "engine"),
            ("Electric motor", "motor"),
            ("Red car", "car"),
            ("Blue bird", "bird"),
            ("White house", "house"),
            ("Golden Gate Bridge", "Bridge"),  # "Golden" and "Gate" removed, "Bridge" kept
            ("Eiffel Tower", "Tower"),  # "Eiffel" removed, "Tower" kept
            ("Mount Everest", "Everest"),  # "Mount" removed, "Everest" kept
            ("Atlantic Ocean", "Ocean"),  # "Atlantic" removed, "Ocean" kept
            ("Pacific Ocean", "Ocean"),  # "Pacific" removed, "Ocean" kept
            ("Great Wall", "Wall"),  # "Great" removed, "Wall" kept
            ("Big Ben", "Ben"),  # "Big" removed, "Ben" kept
            ("Statue of Liberty", "of Liberty"),  # "Statue" removed, "of Liberty" kept
            ("United States", "States"),  # "United" removed, "States" kept
            ("New York", "York"),  # "New" removed, "York" kept
            ("Los Angeles", "Angeles"),  # "Los" removed, "Angeles" kept
            ("San Francisco", "Francisco"),  # "San" removed, "Francisco" kept
            ("Las Vegas", "Vegas"),  # "Las" removed, "Vegas" kept
            ("Rio de Janeiro", "de Janeiro"),  # "Rio" removed, "de Janeiro" kept
            ("São Paulo", "Paulo"),  # "São" removed, "Paulo" kept
            ("México City", "City"),  # "México" removed, "City" kept
            ("Buenos Aires", "Aires"),  # "Buenos" removed, "Aires" kept
            ("Côte d'Azur", "d'Azur"),  # "Côte" removed, "d'Azur" kept
            ("Île-de-France", "de-France"),  # "Île" removed, "de-France" kept
            ("Schrödinger's cat", "cat"),  # "Schrödinger's" removed, "cat" kept
            ("Einstein's theory", "theory"),  # "Einstein's" removed, "theory" kept
            ("Newton's law", "law"),  # "Newton's" removed, "law" kept
            ("Darwin's finches", "finches"),  # "Darwin's" removed, "finches" kept
            ("Mendel's peas", "peas"),  # "Mendel's" removed, "peas" kept
            ("Pavlov's dogs", "dogs"),  # "Pavlov's" removed, "dogs" kept
            ("Watson and Crick", "and Crick"),  # "Watson" removed, "and Crick" kept
            ("Marie Curie", "Curie"),  # "Marie" removed, "Curie" kept
            ("Albert Einstein", "Einstein"),  # "Albert" removed, "Einstein" kept
            ("Isaac Newton", "Newton"),  # "Isaac" removed, "Newton" kept
            ("Charles Darwin", "Darwin"),  # "Charles" removed, "Darwin" kept
            ("Gregor Mendel", "Mendel"),  # "Gregor" removed, "Mendel" kept
            ("Ivan Pavlov", "Pavlov"),  # "Ivan" removed, "Pavlov" kept
            ("James Watson", "Watson"),  # "James" removed, "Watson" kept
            ("Francis Crick", "Crick"),  # "Francis" removed, "Crick" kept
        ]
        
        print("🧪 Testing capitalized word filtering...")
        print("=" * 60)
        
        all_passed = True
        
        for input_text, expected_output in test_cases:
            result = _filter_capitalized_words(input_text)
            status = "✅" if result == expected_output else "❌"
            print(f"{status} '{input_text}' -> '{result}' (expected: '{expected_output}')")
            
            if result != expected_output:
                all_passed = False
        
        print("\n" + "=" * 60)
        if all_passed:
            print("🎉 All tests passed!")
        else:
            print("❌ Some tests failed!")
            return False
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

if __name__ == "__main__":
    success = test_filter()
    sys.exit(0 if success else 1) 