# Vendored unchanged from HumanLM official recipe; Apache-2.0.
import json
import hashlib

def format_persona(persona: dict, field_dropout_prob: float = 0.0, item_dropout_prob: float = 0.0, seed: int = 42) -> str:
    """Parse persona dict to a readable string with deterministic field-level and item-level dropout
    
    Args:
        persona: Dictionary containing persona information
        field_dropout_prob: Probability used to compute number of fields to drop (0.0 to 1.0)
        item_dropout_prob: Probability of dropping each item within kept fields (0.0 to 1.0)
        seed: Random seed for deterministic dropout
    """
    import hashlib
    import json
    if isinstance(persona, str):
        return persona

    # Helper: deterministic hash-based decision
    persona_id = json.dumps(persona, sort_keys=True)
    
    def hash_decision(key: str, threshold: float) -> bool:
        """Returns True if hash of key is below threshold"""
        if threshold == 0.0:
            return False
        hash_val = int(hashlib.md5(f"{seed}_{persona_id}_{key}".encode()).hexdigest(), 16)
        return (hash_val % 10000) / 10000.0 < threshold
    
    # Step 1: Field-level dropout - determine which fields to keep
    demographics_has_content = any(v and str(v).strip() != "NA" for k, v in persona.get("demographics", {}).items())
    
    if field_dropout_prob == 0.0:
        kept_fields = {"demographics", "interests", "values", "communication", "statistics"}
    else:
        # Determine pool of fields that can be dropped
        if demographics_has_content:
            all_fields = ["demographics", "interests", "values", "communication", "statistics"]
            max_drop = 4  # Keep at least 1 field
        else:
            all_fields = ["interests", "values", "communication", "statistics"]
            max_drop = 3  # Keep at least 1 field
        
        num_drop = min(int(field_dropout_prob * 5), max_drop)
        num_keep = len(all_fields) - num_drop
        
        # Sort fields by hash and keep top num_keep
        field_hashes = [(int(hashlib.md5(f"{seed}_{persona_id}_field_{f}".encode()).hexdigest(), 16), f) 
                        for f in all_fields]
        field_hashes.sort()
        kept_fields = set(f for _, f in field_hashes[:num_keep])
    
    # Step 2: Build output with item-level dropout on kept fields
    lines = []
    total_items, dropped_items = 0, 0
    
    # Demographics
    if "demographics" not in kept_fields or not demographics_has_content:
        lines.append("Demographics: Missing")
    else:
        demo_items = []
        for k, v in persona["demographics"].items():
            if v and str(v).strip() != "NA":
                total_items += 1
                if hash_decision(f"item_{k}:{v}", item_dropout_prob):
                    dropped_items += 1
                else:
                    demo_items.append(f"  {k}: {v}")
        
        if demo_items:
            lines.append("Demographics:")
            lines.extend(demo_items)
        else:
            lines.append("Demographics: Missing")
    
    # Other aspects
    for aspect in ["interests", "values", "communication", "statistics"]:
        if aspect not in kept_fields:
            lines.append(f"{aspect.capitalize()}: Missing")
        else:
            kept_items = []
            for item in persona.get(aspect, []):
                total_items += 1
                if hash_decision(f"item_{item}", item_dropout_prob):
                    dropped_items += 1
                else:
                    kept_items.append(item)
            
            if kept_items:
                lines.append(f"{aspect.capitalize()}: \n  " + '\n  '.join(kept_items))
            else:
                lines.append(f"{aspect.capitalize()}: Missing")
    
    result = "\n".join(lines)
    # Logging
    if field_dropout_prob > 0.0 or item_dropout_prob > 0.0:
        kept = sorted(kept_fields)
        item_rate = f"{dropped_items/total_items:.1%}" if total_items > 0 else "0.0%"
        print(f"Dropout - Fields: kept {kept}, Items: {dropped_items}/{total_items} " +
              f"({item_rate} vs target {item_dropout_prob:.1%})")
    
        print(result)
        print("---------------------")
    return result
