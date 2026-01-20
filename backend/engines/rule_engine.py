"""
Rule Engine
Fast rule-based responses for trivial queries
"""

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Callable, Dict, List, Any
import math

from backend.db.models import TierType
from backend.router.routing import ExecutionResult


@dataclass
class Rule:
    """A single rule definition"""
    name: str
    patterns: List[str]  # Regex patterns to match
    handler: Callable[[str, re.Match], str]  # Function to generate response
    priority: int = 0  # Higher priority = checked first


class RuleEngine:
    """
    Rule-based response engine for trivial queries
    
    Categories:
    - Greetings/Farewells
    - Time/Date queries
    - Basic math
    - Unit conversions
    - Simple definitions
    """
    
    def __init__(self):
        self.rules: List[Rule] = []
        self._register_default_rules()
    
    def _register_default_rules(self):
        """Register all default rules"""
        # Greetings (highest priority)
        self.add_rule(Rule(
            name="greeting",
            patterns=[
                r"^(hi|hello|hey|greetings|good\s*(morning|afternoon|evening))[\s!.?]*$",
            ],
            handler=self._handle_greeting,
            priority=100
        ))
        
        # Farewells
        self.add_rule(Rule(
            name="farewell",
            patterns=[
                r"^(bye|goodbye|see\s*you|farewell|later|take\s*care)[\s!.?]*$",
            ],
            handler=self._handle_farewell,
            priority=100
        ))
        
        # Thanks
        self.add_rule(Rule(
            name="thanks",
            patterns=[
                r"^(thanks?|thank\s*you|ty|thx|appreciate\s*it)[\s!.?]*$",
            ],
            handler=self._handle_thanks,
            priority=100
        ))
        
        # Time queries
        self.add_rule(Rule(
            name="time",
            patterns=[
                r"^what('s|\s+is)\s+(the\s+)?(current\s+)?time[\s?]*$",
                r"^(current\s+)?time[\s?]*$",
            ],
            handler=self._handle_time,
            priority=90
        ))
        
        # Date queries
        self.add_rule(Rule(
            name="date",
            patterns=[
                r"^what('s|\s+is)\s+(today'?s?\s+)?(the\s+)?date[\s?]*$",
                r"^(today'?s?\s+)?date[\s?]*$",
                r"^what\s+day\s+is\s+(it|today)[\s?]*$",
            ],
            handler=self._handle_date,
            priority=90
        ))
        
        # Basic arithmetic
        self.add_rule(Rule(
            name="arithmetic",
            patterns=[
                r"^(?:what(?:'s|\s+is)\s+)?(-?\d+(?:\.\d+)?)\s*([\+\-\*\/\^])\s*(-?\d+(?:\.\d+)?)\s*[=?]?\s*$",
            ],
            handler=self._handle_arithmetic,
            priority=80
        ))
        
        # Percentage calculations
        self.add_rule(Rule(
            name="percentage",
            patterns=[
                r"^(?:what(?:'s|\s+is)\s+)?(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)\s*[?]?\s*$",
            ],
            handler=self._handle_percentage,
            priority=75
        ))
        
        # Temperature conversion
        self.add_rule(Rule(
            name="temp_conversion",
            patterns=[
                r"^(?:convert\s+)?(-?\d+(?:\.\d+)?)\s*°?\s*(c|celsius|f|fahrenheit)\s+(?:to|in)\s+(c|celsius|f|fahrenheit)[\s?]*$",
            ],
            handler=self._handle_temp_conversion,
            priority=70
        ))
        
        # Distance conversion
        self.add_rule(Rule(
            name="distance_conversion",
            patterns=[
                r"^(?:convert\s+)?(\d+(?:\.\d+)?)\s*(km|kilometers?|mi|miles?|m|meters?|ft|feet|cm|centimeters?|in|inches?)\s+(?:to|in)\s+(km|kilometers?|mi|miles?|m|meters?|ft|feet|cm|centimeters?|in|inches?)[\s?]*$",
            ],
            handler=self._handle_distance_conversion,
            priority=70
        ))
        
        # Weight conversion
        self.add_rule(Rule(
            name="weight_conversion",
            patterns=[
                r"^(?:convert\s+)?(\d+(?:\.\d+)?)\s*(kg|kilograms?|lb|lbs|pounds?|g|grams?|oz|ounces?)\s+(?:to|in)\s+(kg|kilograms?|lb|lbs|pounds?|g|grams?|oz|ounces?)[\s?]*$",
            ],
            handler=self._handle_weight_conversion,
            priority=70
        ))
    
    def add_rule(self, rule: Rule):
        """Add a rule to the engine"""
        self.rules.append(rule)
        # Keep sorted by priority (descending)
        self.rules.sort(key=lambda r: r.priority, reverse=True)
    
    async def try_answer(self, query: str) -> Optional[ExecutionResult]:
        """
        Try to answer a query using rules
        
        Returns:
            ExecutionResult if a rule matched, None otherwise
        """
        import time
        start_time = time.time()
        
        query_lower = query.lower().strip()
        
        for rule in self.rules:
            for pattern in rule.patterns:
                match = re.match(pattern, query_lower, re.IGNORECASE)
                if match:
                    try:
                        response = rule.handler(query, match)
                        latency = int((time.time() - start_time) * 1000)
                        return ExecutionResult(
                            tier=TierType.RULE,
                            content=response,
                            latency_ms=latency,
                            success=True,
                            quality_score=0.95  # Rules are high quality
                        )
                    except Exception as e:
                        print(f"Rule {rule.name} handler failed: {e}")
                        continue
        
        return None
    
    # =========================================================================
    # Rule Handlers
    # =========================================================================
    
    def _handle_greeting(self, query: str, match: re.Match) -> str:
        """Handle greetings"""
        hour = datetime.now().hour
        if hour < 12:
            time_greeting = "Good morning"
        elif hour < 17:
            time_greeting = "Good afternoon"
        else:
            time_greeting = "Good evening"
        
        return f"{time_greeting}! How can I help you today?"
    
    def _handle_farewell(self, query: str, match: re.Match) -> str:
        """Handle farewells"""
        return "Goodbye! Have a great day!"
    
    def _handle_thanks(self, query: str, match: re.Match) -> str:
        """Handle thanks"""
        return "You're welcome! Is there anything else I can help with?"
    
    def _handle_time(self, query: str, match: re.Match) -> str:
        """Handle time queries"""
        now = datetime.now()
        return f"The current time is {now.strftime('%I:%M %p')}."
    
    def _handle_date(self, query: str, match: re.Match) -> str:
        """Handle date queries"""
        now = datetime.now()
        return f"Today is {now.strftime('%A, %B %d, %Y')}."
    
    def _handle_arithmetic(self, query: str, match: re.Match) -> str:
        """Handle basic arithmetic"""
        num1 = float(match.group(1))
        operator = match.group(2)
        num2 = float(match.group(3))
        
        if operator == '+':
            result = num1 + num2
        elif operator == '-':
            result = num1 - num2
        elif operator == '*':
            result = num1 * num2
        elif operator == '/':
            if num2 == 0:
                return "Cannot divide by zero."
            result = num1 / num2
        elif operator == '^':
            result = num1 ** num2
        else:
            raise ValueError(f"Unknown operator: {operator}")
        
        # Format nicely
        if result == int(result):
            result_str = str(int(result))
        else:
            result_str = f"{result:.6g}"
        
        return f"{num1} {operator} {num2} = {result_str}"
    
    def _handle_percentage(self, query: str, match: re.Match) -> str:
        """Handle percentage calculations"""
        percent = float(match.group(1))
        number = float(match.group(2))
        result = (percent / 100) * number
        
        if result == int(result):
            result_str = str(int(result))
        else:
            result_str = f"{result:.2f}"
        
        return f"{percent}% of {number} is {result_str}."
    
    def _handle_temp_conversion(self, query: str, match: re.Match) -> str:
        """Handle temperature conversion"""
        value = float(match.group(1))
        from_unit = match.group(2).lower()[0]  # 'c' or 'f'
        to_unit = match.group(3).lower()[0]
        
        if from_unit == to_unit:
            return f"{value}° is already in that unit."
        
        if from_unit == 'c':
            result = (value * 9/5) + 32
            return f"{value}°C is {result:.1f}°F."
        else:
            result = (value - 32) * 5/9
            return f"{value}°F is {result:.1f}°C."
    
    def _handle_distance_conversion(self, query: str, match: re.Match) -> str:
        """Handle distance conversion"""
        value = float(match.group(1))
        from_unit = self._normalize_distance_unit(match.group(2))
        to_unit = self._normalize_distance_unit(match.group(3))
        
        # Convert to meters first
        to_meters = {
            'km': 1000,
            'm': 1,
            'cm': 0.01,
            'mi': 1609.344,
            'ft': 0.3048,
            'in': 0.0254
        }
        
        from_meters = {k: 1/v for k, v in to_meters.items()}
        
        meters = value * to_meters[from_unit]
        result = meters * from_meters[to_unit]
        
        return f"{value} {from_unit} is {result:.4g} {to_unit}."
    
    def _handle_weight_conversion(self, query: str, match: re.Match) -> str:
        """Handle weight conversion"""
        value = float(match.group(1))
        from_unit = self._normalize_weight_unit(match.group(2))
        to_unit = self._normalize_weight_unit(match.group(3))
        
        # Convert to grams first
        to_grams = {
            'kg': 1000,
            'g': 1,
            'lb': 453.592,
            'oz': 28.3495
        }
        
        from_grams = {k: 1/v for k, v in to_grams.items()}
        
        grams = value * to_grams[from_unit]
        result = grams * from_grams[to_unit]
        
        return f"{value} {from_unit} is {result:.4g} {to_unit}."
    
    def _normalize_distance_unit(self, unit: str) -> str:
        """Normalize distance unit to standard form"""
        unit = unit.lower()
        if unit.startswith('km') or unit == 'kilometers':
            return 'km'
        elif unit.startswith('mi'):
            return 'mi'
        elif unit == 'm' or unit.startswith('meter'):
            return 'm'
        elif unit.startswith('ft') or unit == 'feet':
            return 'ft'
        elif unit.startswith('cm') or unit.startswith('centimeter'):
            return 'cm'
        elif unit.startswith('in'):
            return 'in'
        return unit
    
    def _normalize_weight_unit(self, unit: str) -> str:
        """Normalize weight unit to standard form"""
        unit = unit.lower()
        if unit.startswith('kg') or unit.startswith('kilogram'):
            return 'kg'
        elif unit in ('lb', 'lbs') or unit.startswith('pound'):
            return 'lb'
        elif unit == 'g' or unit.startswith('gram'):
            return 'g'
        elif unit.startswith('oz') or unit.startswith('ounce'):
            return 'oz'
        return unit


# Singleton instance
_rule_engine: Optional[RuleEngine] = None


def get_rule_engine() -> RuleEngine:
    """Get singleton rule engine instance"""
    global _rule_engine
    if _rule_engine is None:
        _rule_engine = RuleEngine()
    return _rule_engine
