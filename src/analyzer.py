"""
Code Analysis Module for AI Code Review Agent
Handles static analysis, complexity scoring, and issue detection
"""

import ast
import re
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import numpy as np
from radon.complexity import cc_visit
from radon.metrics import mi_visit, h_visit
import pylint.lint
from io import StringIO
import sys


@dataclass
class CodeIssue:
    """Represents a code quality issue"""
    type: str
    severity: str  # low, medium, high, critical
    line: Optional[int]
    message: str
    suggestion: Optional[str] = None


class ComplexityAnalyzer:
    """Analyzes code complexity and extracts features for ML models"""
    
    def __init__(self):
        self.supported_languages = ['python', 'javascript', 'typescript']
    
    def extract_features(self, code: str, language: str = 'python') -> List[float]:
        """Extract numerical features for ML model input"""
        
        if language not in self.supported_languages:
            # Return default features for unsupported languages
            return [0.5] * 15
        
        features = []
        
        try:
            if language == 'python':
                features = self._extract_python_features(code)
            else:
                # Simplified features for other languages
                features = self._extract_generic_features(code)
                
        except Exception as e:
            print(f"Feature extraction error: {e}")
            # Return default features on error
            features = [0.5] * 15
        
        return features
    
    def _extract_python_features(self, code: str) -> List[float]:
        """Extract Python-specific features"""
        features = []
        
        try:
            # Parse AST
            tree = ast.parse(code)
            
            # Basic metrics
            lines = code.split('\n')
            features.append(len(lines))  # Total lines
            features.append(len([l for l in lines if l.strip()]))  # Non-empty lines
            features.append(len([l for l in lines if l.strip().startswith('#')]))  # Comment lines
            
            # AST-based features
            features.append(len(list(ast.walk(tree))))  # Total AST nodes
            features.append(len([n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]))  # Functions
            features.append(len([n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]))  # Classes
            features.append(len([n for n in ast.walk(tree) if isinstance(n, ast.Import)]))  # Imports
            features.append(len([n for n in ast.walk(tree) if isinstance(n, ast.For)]))  # For loops
            features.append(len([n for n in ast.walk(tree) if isinstance(n, ast.While)]))  # While loops
            features.append(len([n for n in ast.walk(tree) if isinstance(n, ast.If)]))  # If statements
            features.append(len([n for n in ast.walk(tree) if isinstance(n, ast.Try)]))  # Try blocks
            
            # Complexity metrics using radon
            try:
                complexity_blocks = cc_visit(code)
                avg_complexity = np.mean([block.complexity for block in complexity_blocks]) if complexity_blocks else 1
                max_complexity = max([block.complexity for block in complexity_blocks]) if complexity_blocks else 1
                features.append(avg_complexity)
                features.append(max_complexity)
            except:
                features.extend([1.0, 1.0])
            
            # Maintainability index
            try:
                mi_score = mi_visit(code, multi=True)
                features.append(mi_score)
            except:
                features.append(50.0)  # Default MI score
            
            # Halstead metrics
            try:
                halstead = h_visit(code)
                features.append(halstead.total.volume if halstead.total else 0)
            except:
                features.append(0.0)
            
        except Exception as e:
            print(f"Python feature extraction error: {e}")
            features = [0.0] * 15
        
        # Normalize features to reasonable ranges
        return self._normalize_features(features)
    
    def _extract_generic_features(self, code: str) -> List[float]:
        """Extract language-agnostic features"""
        lines = code.split('\n')
        
        features = [
            len(lines),  # Total lines
            len([l for l in lines if l.strip()]),  # Non-empty lines
            len([l for l in lines if '//' in l or '#' in l or '/*' in l]),  # Comment lines
            len(re.findall(r'\bfunction\b|\bdef\b|\bfunc\b', code, re.IGNORECASE)),  # Functions
            len(re.findall(r'\bclass\b', code, re.IGNORECASE)),  # Classes
            len(re.findall(r'\bimport\b|\brequire\b|\binclude\b', code, re.IGNORECASE)),  # Imports
            len(re.findall(r'\bfor\b|\bwhile\b', code, re.IGNORECASE)),  # Loops
            len(re.findall(r'\bif\b|\bswitch\b', code, re.IGNORECASE)),  # Conditionals
            len(re.findall(r'\btry\b|\bcatch\b', code, re.IGNORECASE)),  # Error handling
            len(re.findall(r'[\{\[\(]', code)),  # Opening brackets (nesting indicator)
            len(re.findall(r'[a-zA-Z_][a-zA-Z0-9_]*', code)),  # Identifiers
            len(code),  # Total characters
            0.0,  # Placeholder for complexity
            0.0,  # Placeholder for maintainability
            0.0   # Placeholder for volume
        ]
        
        return self._normalize_features(features)
    
    def _normalize_features(self, features: List[float]) -> List[float]:
        """Normalize features to 0-1 range for ML model"""
        normalized = []
        
        # Define normalization bounds for each feature
        bounds = [
            (0, 1000),    # lines
            (0, 1000),    # non-empty lines  
            (0, 200),     # comments
            (0, 500),     # ast nodes
            (0, 50),      # functions
            (0, 20),      # classes
            (0, 50),      # imports
            (0, 50),      # for loops
            (0, 20),      # while loops
            (0, 100),     # if statements
            (0, 20),      # try blocks
            (1, 30),      # avg complexity
            (1, 50),      # max complexity
            (0, 100),     # maintainability
            (0, 10000)    # volume
        ]
        
        for i, (feature, (min_val, max_val)) in enumerate(zip(features, bounds)):
            if i < len(features):
                normalized_val = (feature - min_val) / (max_val - min_val)
                normalized.append(max(0, min(1, normalized_val)))
            else:
                normalized.append(0.5)  # Default for missing features
        
        # Ensure we have exactly 15 features
        while len(normalized) < 15:
            normalized.append(0.5)
        
        return normalized[:15]
    
    def find_issues(self, code: str, language: str = 'python') -> List[Dict[str, Any]]:
        """Find code quality issues using static analysis"""
        issues = []
        
        if language == 'python':
            issues.extend(self._find_python_issues(code))
        
        # Add generic issues for all languages
        issues.extend(self._find_generic_issues(code))
        
        return [issue.__dict__ for issue in issues]
    
    def _find_python_issues(self, code: str) -> List[CodeIssue]:
        """Find Python-specific issues"""
        issues = []
        
        try:
            # Parse AST for structural issues
            tree = ast.parse(code)
            
            # Check for common issues
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    # Long function check
                    if hasattr(node, 'lineno') and hasattr(node, 'end_lineno'):
                        if node.end_lineno and node.lineno:
                            func_length = node.end_lineno - node.lineno
                            if func_length > 50:
                                issues.append(CodeIssue(
                                    type="complexity",
                                    severity="medium",
                                    line=node.lineno,
                                    message=f"Function '{node.name}' is too long ({func_length} lines)",
                                    suggestion="Consider breaking this function into smaller functions"
                                ))
                    
                    # Too many parameters
                    if len(node.args.args) > 5:
                        issues.append(CodeIssue(
                            type="design",
                            severity="medium", 
                            line=node.lineno,
                            message=f"Function '{node.name}' has too many parameters ({len(node.args.args)})",
                            suggestion="Consider using a configuration object or reducing parameters"
                        ))
                
                elif isinstance(node, ast.ClassDef):
                    # Count methods in class
                    methods = [n for n in node.body if isinstance(n, ast.FunctionDef)]
                    if len(methods) > 20:
                        issues.append(CodeIssue(
                            type="design",
                            severity="high",
                            line=node.lineno,
                            message=f"Class '{node.name}' has too many methods ({len(methods)})",
                            suggestion="Consider splitting this class into smaller, focused classes"
                        ))
        
        except SyntaxError as e:
            issues.append(CodeIssue(
                type="syntax",
                severity="critical",
                line=getattr(e, 'lineno', None),
                message=f"Syntax error: {e.msg}",
                suggestion="Fix the syntax error before proceeding"
            ))
        except Exception as e:
            issues.append(CodeIssue(
                type="analysis",
                severity="low",
                line=None,
                message=f"Analysis warning: {str(e)}",
                suggestion="Manual review recommended"
            ))
        
        return issues
    
    def _find_generic_issues(self, code: str) -> List[CodeIssue]:
        """Find language-agnostic issues"""
        issues = []
        lines = code.split('\n')
        
        for i, line in enumerate(lines, 1):
            # Long lines
            if len(line) > 120:
                issues.append(CodeIssue(
                    type="style",
                    severity="low",
                    line=i,
                    message=f"Line too long ({len(line)} characters)",
                    suggestion="Break long lines for better readability"
                ))
            
            # TODO comments
            if 'TODO' in line.upper() or 'FIXME' in line.upper():
                issues.append(CodeIssue(
                    type="maintenance",
                    severity="low",
                    line=i,
                    message="TODO/FIXME comment found",
                    suggestion="Address the TODO item or create a proper issue"
                ))
        
        # Check for code duplication (simplified)
        line_counts = {}
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            if len(stripped) > 10 and not stripped.startswith('#'):
                if stripped in line_counts:
                    line_counts[stripped].append(i)
                else:
                    line_counts[stripped] = [i]
        
        for line_content, line_numbers in line_counts.items():
            if len(line_numbers) > 2:
                issues.append(CodeIssue(
                    type="duplication",
                    severity="medium",
                    line=line_numbers[0],
                    message=f"Potential code duplication found (lines: {', '.join(map(str, line_numbers))})",
                    suggestion="Consider extracting duplicated code into a function"
                ))
        
        return issues
    
    def generate_suggestions(self, complexity_score: float, issues: List[Dict]) -> List[str]:
        """Generate improvement suggestions based on analysis"""
        suggestions = []
        
        # Complexity-based suggestions
        if complexity_score > 0.8:
            suggestions.append("Consider refactoring complex functions into smaller, more focused functions")
            suggestions.append("Add more comments to explain complex logic")
        elif complexity_score > 0.6:
            suggestions.append("Some functions could benefit from simplification")
        
        # Issue-based suggestions
        issue_types = [issue['type'] for issue in issues]
        
        if 'complexity' in issue_types:
            suggestions.append("Break down large functions to improve maintainability")
        
        if 'design' in issue_types:
            suggestions.append("Review class and function design for better separation of concerns")
        
        if 'duplication' in issue_types:
            suggestions.append("Extract common code patterns into reusable functions")
        
        if 'style' in issue_types:
            suggestions.append("Follow consistent code formatting and style guidelines")
        
        if len(issues) == 0 and complexity_score < 0.3:
            suggestions.append("Great job! Your code looks clean and well-structured")
        
        return suggestions[:5]  # Limit to top 5 suggestions
