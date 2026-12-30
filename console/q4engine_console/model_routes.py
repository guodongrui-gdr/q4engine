"""Authenticated model profile editing and process previews."""

from __future__ import annotations

import asyncio
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from .control import Control
from .process import ProcessManager
from .process_models import Model

Options = dict[str, float | int | bool | str]


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class LaunchAction(_Input):
    action: Literal["start", "stop", "switch", "restart", "restore"]
    model_id: str | None = None


class _Preset(_Input):
    id: str
    name: str = Field(min_length=1, max_length=48)
    expected_options: Options | None = None


class _SavePreset(_Preset):
    options: Options


def model_routes(process: ProcessManager, control: Control) -> APIRouter:
    router = APIRouter(prefix="/models")

    @router.get("/log")
    async def engine_log() -> Model:
        return await asyncio.to_thread(process.tail_log)

    @router.post("/preview")
    async def preview(payload: LaunchAction) -> Model:
        async with control.exclusive():
            return await asyncio.to_thread(process.preview, payload.action, payload.model_id)

    @router.post("/presets")
    async def save_preset(payload: _SavePreset) -> Model:
        async with control.exclusive():
            return await asyncio.to_thread(process.preset, payload.model_dump(exclude_unset=True))

    @router.post("/presets/delete")
    async def delete_preset(payload: _Preset) -> Model:
        async with control.exclusive():
            return await asyncio.to_thread(
                process.preset, payload.model_dump(exclude_unset=True), delete=True
            )

    return router
