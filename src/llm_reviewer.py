"""
LLM-powered Code Review Module
Integrates with various LLM providers for intelligent code review
"""

import asyncio
import json
import os
from typing import Dict, List, Optional, Any
import httpx
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ReviewContext:
    """Context for LLM code review"""
    code: str
    language: str
    complexity_score: float
    issues: List[Dict[str, Any]]
    context: Optional[str] = None
    review_level: str = "standard"


class LLMReviewer:
    """LLM-powered code reviewer with multiple provider support"""
    
    def __init__(self, model_endpoint: str = "local", api_key: Optional[str] = None):
        self.endpoint = model_endpoint
        self.api_key = api_key
        self.client = httpx.AsyncClient(timeout=30.0)
        self.model_name = self._determine_model_name()
        
    def _determine_model_name(self) -> str:
        """Determine the model name based on endpoint"""
        if self.endpoint == "local":
            return "phi-3-mini"
        elif "openai" in self.endpoint.lower():
            return "gpt-3.5-turbo"
        elif "anthropic" in self.endpoint.lower():
            return "claude-3-haiku"
        else:
            return "unknown"
    
    async def review_code(
        self, 
        code: str, 
        context: Optional[str] = None,
        complexity_score: float = 0.5,
        issues: List[Dict] = None,
        level: str = "standard"
    ) -> Optional[str]:
        """
        Generate LLM-powered code review
        
        Args:
            code: Code to review
            context: Additional context about the code
            complexity_score: ML-computed complexity score (0-1)
            issues: List of detected issues
            level: Review level (basic, standard, thorough)
        
        Returns:
            LLM-generated review text or None if failed
        """
        
        if issues is None:
            issues = []
        
        try:
            review_context = ReviewContext(
                code=code,
                language="python",  # Default, could be detected
                complexity_score=complexity_score,
                issues=issues,
                context=context,
                review_level=level
            )
            
            prompt = self._build_review_prompt(review_context)
            
            if self.endpoint == "local":
                return await self._call_local_llm(prompt)
            elif "openai" in self.endpoint.lower():
                return await self._call_openai(prompt)
            elif "anthropic" in self.endpoint.lower():
                return await self._call_anthropic(prompt)
            else:
                return await self._call_generic_api(prompt)
                
        except Exception as e:
            logger.error(f"LLM review failed: {e}")
            return self._generate_fallback_review(complexity_score, issues)
    
    def _build_review_prompt(self, context: ReviewContext) -> str:
        """Build the review prompt for the LLM"""
        
        prompt_parts = [
            "You are an expert code reviewer. Please analyze the following code and provide constructive feedback.",
            "",
            "**Code to Review:**",
            f"```{context.language}",
            context.code,
            "```",
            "",
            f"**Context:** {context.context or 'No additional context provided'}",
            "",
            f"**Automated Analysis Results:**",
            f"- Complexity Score: {context.complexity_score:.2f} (0=simple, 1=very complex)",
            f"- Issues Found: {len(context.issues)} issues detected",
            ""
        ]
        
        # Add detected issues
        if context.issues:
            prompt_parts.append("**Detected Issues:**")
            for i, issue in enumerate(context.issues[:5], 1):  # Limit to top 5 issues
                prompt_parts.append(f"{i}. {issue.get('type', 'unknown').title()}: {issue.get('message', 'No message')}")
                if issue.get('line'):
                    prompt_parts[-1] += f" (Line {issue['line']})"
            prompt_parts.append("")
        
        # Add review level specific instructions
        if context.review_level == "basic":
            prompt_parts.extend([
                "**Review Focus:** Provide a brief summary of code quality and 2-3 key improvement suggestions.",
                "Keep the review concise and focus on the most important issues."
            ])
        elif context.review_level == "thorough":
            prompt_parts.extend([
                "**Review Focus:** Provide a comprehensive analysis including:",
                "- Code structure and design patterns",
                "- Performance considerations", 
                "- Security implications",
                "- Maintainability and readability",
                "- Best practices and conventions",
                "- Specific refactoring suggestions"
            ])
        else:  # standard
            prompt_parts.extend([
                "**Review Focus:** Provide a balanced review covering:",
                "- Overall code quality assessment",
                "- Key areas for improvement",
                "- Positive aspects of the code",
                "- 3-5 specific, actionable recommendations"
            ])
        
        prompt_parts.extend([
            "",
            "**Instructions:**",
            "- Be constructive and specific in your feedback",
            "- Mention both strengths and areas for improvement", 
            "- Provide actionable suggestions",
            "- Consider the complexity score and detected issues in your analysis",
            "- Format your response in clear sections",
            "",
            "**Your Review:**"
        ])
        
        return "\n".join(prompt_parts)
    
    async def _call_local_llm(self, prompt: str) -> Optional[str]:
        """Call local LLM API (e.g., Docker Model Runner)"""
        try:
            # Assume local LLM is running on port 8001 (from docker-compose)
            url = "http://model-runner:8080/v1/chat/completions"
            
            payload = {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": "You are a helpful code review assistant."},
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": 1000,
                "temperature": 0.3
            }
            
            response = await self.client.post(url, json=payload)
            response.raise_for_status()
            
            data = response.json()
            return data["choices"][0]["message"]["content"]
            
        except Exception as e:
            logger.error(f"Local LLM call failed: {e}")
            return None
    
    async def _call_openai(self, prompt: str) -> Optional[str]:
        """Call OpenAI API"""
        try:
            if not self.api_key:
                logger.warning("OpenAI API key not provided")
                return None
            
            url = "https://api.openai.com/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": "You are an expert code reviewer."},
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": 1000,
                "temperature": 0.3
            }
            
            response = await self.client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            
            data = response.json()
            return data["choices"][0]["message"]["content"]
            
        except Exception as e:
            logger.error(f"OpenAI API call failed: {e}")
            return None
    
    async def _call_anthropic(self, prompt: str) -> Optional[str]:
        """Call Anthropic Claude API"""
        try:
            if not self.api_key:
                logger.warning("Anthropic API key not provided")
                return None
            
            url = "https://api.anthropic.com/v1/messages"
            headers = {
                "x-api-key": self.api_key,
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01"
            }
            
            payload = {
                "model": self.model_name,
                "max_tokens": 1000,
                "messages": [
                    {"role": "user", "content": prompt}
                ]
            }
            
            response = await self.client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            
            data = response.json()
            return data["content"][0]["text"]
            
        except Exception as e:
            logger.error(f"Anthropic API call failed: {e}")
            return None
    
    async def _call_generic_api(self, prompt: str) -> Optional[str]:
        """Call a generic LLM API endpoint"""
        try:
            payload = {
                "prompt": prompt,
                "max_tokens": 1000,
                "temperature": 0.3
            }
            
            response = await self.client.post(self.endpoint, json=payload)
            response.raise_for_status()
            
            data = response.json()
            # Try common response formats
            if "response" in data:
                return data["response"]
            elif "text" in data:
                return data["text"]
            elif "content" in data:
                return data["content"]
            else:
                return str(data)
                
        except Exception as e:
            logger.error(f"Generic API call failed: {e}")
            return None
    
    def _generate_fallback_review(self, complexity_score: float, issues: List[Dict]) -> str:
        """Generate a basic fallback review when LLM is unavailable"""
        
        review_parts = ["**Automated Code Review**", ""]
        
        # Complexity assessment
        if complexity_score > 0.8:
            review_parts.append("⚠️ **High Complexity Detected**")
            review_parts.append("This code has high complexity that may impact maintainability.")
            review_parts.append("Consider refactoring into smaller, more focused functions.")
        elif complexity_score > 0.6:
            review_parts.append("⚡ **Moderate Complexity**")
            review_parts.append("The code complexity is moderate. Some simplification could be beneficial.")
        else:
            review_parts.append("✅ **Good Complexity Level**")
            review_parts.append("The code complexity is at an acceptable level.")
        
        review_parts.append("")
        
        # Issues summary
        if issues:
            review_parts.append(f"**Issues Found:** {len(issues)} issues detected")
            
            issue_types = {}
            for issue in issues:
                issue_type = issue.get('type', 'unknown')
                issue_types[issue_type] = issue_types.get(issue_type, 0) + 1
            
            for issue_type, count in issue_types.items():
                review_parts.append(f"- {issue_type.title()}: {count} issue(s)")
            
            review_parts.extend([
                "",
                "**Recommendations:**",
                "- Review and address the detected issues",
                "- Consider implementing automated code quality checks",
                "- Add unit tests if not present"
            ])
        else:
            review_parts.extend([
                "**No Major Issues Detected**",
                "",
                "The automated analysis didn't find major issues, but consider:",
                "- Adding comprehensive documentation",
                "- Implementing error handling",
                "- Adding unit tests for better coverage"
            ])
        
        review_parts.extend([
            "",
            "*Note: This is a basic automated review. For detailed analysis, enable LLM integration.*"
        ])
        
        return "\n".join(review_parts)
    
    async def close(self):
        """Close the HTTP client"""
        await self.client.aclose()
    
    def get_config(self) -> Dict[str, Any]:
        """Get reviewer configuration"""
        return {
            "endpoint": self.endpoint,
            "model_name": self.model_name,
            "has_api_key": bool(self.api_key)
        }
