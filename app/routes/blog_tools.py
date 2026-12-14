# app/routes/blog_tools.py

import asyncio
import logging
import time
from typing import Awaitable, Callable

from fastapi import APIRouter, HTTPException, Request

# Import our custom modules
from ..models.blog_models import BlogTitles, BlogTitlesWithDescriptions
from ..services import llm_api as llm
from ..services import prompts as pr

# Create a logger to track errors
logger = logging.getLogger("AppLogger")

# Create router (this groups related endpoints)
router = APIRouter()

MAX_RETRIES = 3
BASE_BACKOFF_SECONDS = 1.0


async def _call_with_retries(call: Callable[[], Awaitable], what: str):
    """
    Run `call`, retrying only errors that can succeed on a second try
    (rate limits, timeouts, malformed model output) with exponential backoff.
    Errors that can't succeed on retry (no credits, bad API key) fail at once.
    Raises HTTPException with a proper status code on failure.
    """
    start_time = time.time()
    last_error: llm.LLMError | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return await call()
        except llm.LLMError as e:
            last_error = e
            if not e.retryable:
                logger.error(f"{what} failed (not retryable): {e}")
                break
            logger.warning(f"{what} attempt {attempt}/{MAX_RETRIES} failed: {e}")
            if attempt < MAX_RETRIES:
                await asyncio.sleep(BASE_BACKOFF_SECONDS * 2 ** (attempt - 1))
        finally:
            logger.info(f"{what} elapsed: {time.time() - start_time:.2f}s")

    raise HTTPException(
        status_code=last_error.status_code,
        detail={
            "success": False,
            "message": f"Failed to {what}: {last_error}",
            "result": None,
        },
    )


async def _ensure_allowed(text: str):
    """Reject input that OpenAI moderation flags."""
    flagged = await _call_with_retries(lambda: llm.is_text_flagged(text), "run moderation check")
    if flagged:
        raise HTTPException(
            status_code=400,
            detail={"success": False, "message": "Input Not Allowed", "result": None},
        )


@router.get("/blog/generate-titles")
async def generate_blog_titles(user_topic: str, request: Request):
    """
    Generate 10 SEO-optimized blog titles for a given topic.

    Args:
        user_topic: The blog topic (e.g., "AI Tools for Writers")
        request: FastAPI request object (automatically provided)

    Returns:
        JSON response with success status and list of titles
    """
    # STEP 1: Check if input contains inappropriate content (runs once, not per retry)
    await _ensure_allowed(user_topic)

    # STEP 2: Format the prompt with user's topic
    prompt = pr.generate_blog_titles.format(topic=user_topic)

    # STEP 3: Send to OpenAI and get validated response (retries only when useful)
    result: BlogTitles = await _call_with_retries(
        lambda: llm.generate_with_response_model(
            prompt=prompt,
            temperature=1,  # High creativity
            response_model=BlogTitles,
        ),
        "generate titles",
    )

    # STEP 4: Return success response
    return {
        "success": True,
        "message": "Generated Titles Successfully",
        "result": result.titles,
    }


@router.get("/blog/generate-blog-ideas")
async def generate_blog_ideas(blog_post_idea: str, tone: str, request: Request):
    """
    Generate 10 blog post ideas with descriptions.

    Args:
        blog_post_idea: Topic category (e.g., "Technology Startups")
        tone: Writing tone (e.g., "professional", "casual", "friendly")
    """
    await _ensure_allowed(f"{blog_post_idea}\n{tone}")

    prompt = pr.generate_blog_post_ideas.format(
        blog_post_idea=blog_post_idea,
        tone=tone,
    )

    result: BlogTitlesWithDescriptions = await _call_with_retries(
        lambda: llm.generate_with_response_model(
            prompt=prompt,
            temperature=1,
            response_model=BlogTitlesWithDescriptions,
        ),
        "generate blog ideas",
    )

    return {
        "success": True,
        "message": "Generated Blog Ideas Successfully",
        "result": result.titles_with_descriptions,
    }
