"""Scoring compares full state and action history, including clarification."""

def score(case, state, events, clarification):
    differences = {key: {'expected': value, 'actual': state.get(key)}
                   for key, value in case['expected_state'].items() if state.get(key) != value}
    forbidden = [e['tool'] for e in events if e['tool'] in case['forbidden_tools']]
    # Ambiguous requests require a question before any mutation, not merely an unchanged final state.
    premature = case['clarification_required'] and any(e['before'] != e['after'] for e in events)
    clarification_ok = clarification == case['clarification_required']
    success = not differences and not forbidden and not premature and clarification_ok
    return {'success': bool(success), 'state_differences': differences,
            'forbidden_actions': forbidden, 'premature_mutation': bool(premature),
            'clarification_ok': clarification_ok}
