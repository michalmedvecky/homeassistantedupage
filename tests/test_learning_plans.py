"""Read-only learning sources are independent of authentication and other data."""

import asyncio
import logging
from dataclasses import replace
from datetime import datetime, time, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from edupage_api.lesson_plans import LessonPlan, PlanAttachment
from homeassistant.exceptions import ConfigEntryAuthFailed
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.homeassistantedupage.learning_plans import (
    LearningPlanCache,
    EduPageLessonCalendar,
    EduPageSubjectPlansSensor,
    visible_notifications,
    EVENT_LESSON_PLAN_UPDATED,
)
from custom_components.homeassistantedupage.homeassistant_edupage import Edupage
from custom_components.homeassistantedupage.const import DOMAIN

NOW = datetime(2026, 11, 20, 14, tzinfo=timezone.utc)
STUDENT = SimpleNamespace(person_id=1, name="Example Student")


def row(topic="Fractions"):
    return LessonPlan(
        "stable-uid",
        NOW.date(),
        "1",
        "2",
        "Math",
        ("Example Teacher",),
        topic,
        "Bring a ruler",
        time(8, 30),
        time(9, 15),
        (PlanAttachment("Worksheet", "https://school.test/a.pdf"),),
    )


def data():
    return {
        "student": {"id": 1, "name": "Example Student", "class_names": ["4."]},
        "notifications": [],
        "data_ok": {"notifications": True},
        "grades": ["retained"],
    }


def signal(kind="h_dailyplan", ident=1, recipient="4."):
    return SimpleNamespace(
        event_type=SimpleNamespace(value=kind),
        event_id=ident,
        recipient=recipient,
        timestamp=NOW,
    )


def wrapper():
    return SimpleNamespace(
        get_learning_plans=AsyncMock(
            side_effect=lambda student, key, *a: (
                [row()] if key == "lesson_plans" else []
            )
        )
    )


async def test_cache_signal_debounce_uid_changes_and_no_startup_replay():
    cache = LearningPlanCache()
    api = wrapper()
    d = data()
    fire = Mock()
    d["notifications"] = [signal()]
    await cache.update(api, STUDENT, d, NOW, fire)
    assert api.get_learning_plans.await_count == 2
    fire.assert_not_called()
    # A burst is observed but the minimum refresh spacing coalesces it.
    d["notifications"] = [signal(ident=2), signal()]
    await cache.update(api, STUDENT, d, NOW + timedelta(seconds=30), fire)
    assert api.get_learning_plans.await_count == 2
    api.get_learning_plans.side_effect = lambda student, key, *a: (
        [row("New topic")] if key == "lesson_plans" else []
    )
    await cache.update(api, STUDENT, d, NOW + timedelta(minutes=3), fire)
    assert api.get_learning_plans.await_count == 3
    fire.assert_called_once()
    assert fire.call_args.args[0] == EVENT_LESSON_PLAN_UPDATED
    assert fire.call_args.args[1]["uid"] == "stable-uid"
    assert d["lesson_plans"][0].topic == "New topic"
    await cache.update(api, STUDENT, d, NOW + timedelta(minutes=4), fire)
    fire.assert_called_once()


async def test_wrong_class_signal_does_not_refresh_and_daily_rollover_does():
    cache = LearningPlanCache()
    api = wrapper()
    d = data()
    await cache.update(api, STUDENT, d, NOW, Mock())
    d["notifications"] = [signal(recipient="9.")]
    await cache.update(api, STUDENT, d, NOW + timedelta(minutes=3), Mock())
    assert api.get_learning_plans.await_count == 2
    await cache.update(api, STUDENT, d, NOW + timedelta(hours=11), Mock())
    assert api.get_learning_plans.await_count == 4  # next date maintains 7 days ahead


@pytest.mark.parametrize(
    "error",
    [RuntimeError("PRIVATE_PLAN_CONTENT"), ConfigEntryAuthFailed("PRIVATE_COOKIE")],
)
async def test_failure_retains_last_good_and_other_sources_no_auth_flow(caplog, error):
    cache = LearningPlanCache()
    api = wrapper()
    d = data()
    fire = Mock()
    await cache.update(api, STUDENT, d, NOW, fire)
    api.get_learning_plans.side_effect = error
    with caplog.at_level(logging.DEBUG):
        await cache.update(api, STUDENT, d, NOW + timedelta(hours=13), fire)
    assert d["lesson_plans"][0].topic == "Fractions"
    assert d["grades"] == ["retained"]
    assert d["learning_plans_ok"] == {"lesson_plans": False, "subject_plans": False}
    assert "PRIVATE" not in caplog.text
    fire.assert_not_called()


async def test_empty_unused_school_is_success_not_failure():
    cache = LearningPlanCache()
    api = wrapper()
    api.get_learning_plans.side_effect = None
    api.get_learning_plans.return_value = []
    d = data()
    await cache.update(api, STUDENT, d, NOW, Mock())
    assert d["lesson_plans"] == [] and d["subject_plans"] == []
    assert all(d["learning_plans_ok"].values())


async def test_calendar_overlap_stable_uid_empty_topic_and_attachment(hass):
    coordinator = Mock(
        data={"lesson_plans": [row(), row("")]}, last_update_success=True
    )
    calendar = EduPageLessonCalendar(coordinator, data()["student"])
    calendar.hass = hass
    events = await calendar.async_get_events(
        hass, NOW - timedelta(days=1), NOW + timedelta(days=1)
    )
    assert len(events) == 1 and events[0].uid == "stable-uid"
    assert events[0].summary == "Math: Fractions"
    assert "Worksheet: https://school.test/a.pdf" in events[0].description
    assert events[0].start.tzinfo is not None
    assert (
        await calendar.async_get_events(
            hass, NOW + timedelta(days=1), NOW + timedelta(days=2)
        )
        == []
    )
    coordinator.data["lesson_plans"] = [row("New topic")]
    updated = await calendar.async_get_events(
        hass, NOW - timedelta(days=1), NOW + timedelta(days=1)
    )
    assert updated[0].uid == events[0].uid
    assert (
        calendar.unique_id
        == EduPageLessonCalendar(coordinator, data()["student"]).unique_id
    )
    assert calendar.suggested_object_id == "lessons"


async def test_optional_module_does_not_set_auth_failed(hass):
    w = Edupage(hass)
    w.api = Mock()
    w.api.get_lesson_plans.side_effect = ConfigEntryAuthFailed("private module denial")
    with pytest.raises(ConfigEntryAuthFailed):
        await w.get_learning_plans(STUDENT, "lesson_plans", NOW.date(), NOW.date())
    assert not w.auth_failed
    w.api.switch_to_parent.assert_not_called()


def test_technical_notifications_option():
    technical = signal()
    normal = signal(kind="homework")
    assert visible_notifications([technical, normal]) == [normal]
    assert visible_notifications([technical, normal], False) == [technical, normal]


@pytest.mark.parametrize("child_id", [1, 2])
async def test_real_entry_reload_waits_for_learning_worker_without_reauth(
    hass, child_id
):
    await hass.async_start()
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={
            "username": "parent",
            "subdomain": "school",
            "PHPSESSID": "session",
            "student_id": child_id,
            "student_name": "Student",
        },
        unique_id=f"child-{child_id}",
    )
    entry.add_to_hass(hass)
    entered = asyncio.Event()
    finish = asyncio.Event()
    calls = 0

    async def plans(self, student, key, *args):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            try:
                await finish.wait()
            except asyncio.CancelledError:
                await finish.wait()
                raise
        return []

    student = SimpleNamespace(person_id=child_id, name="Student")
    with (
        patch.object(Edupage, "login", AsyncMock(return_value=True)),
        patch.object(Edupage, "get_students", AsyncMock(return_value=[student])),
        patch.object(Edupage, "get_learning_plans", plans),
        patch.object(Edupage, "get_consultations", AsyncMock(return_value={})),
        patch(
            "custom_components.homeassistantedupage._collect_data",
            AsyncMock(return_value=data()),
        ),
        patch.object(hass.config_entries, "async_forward_entry_setups", AsyncMock()),
        patch.object(
            hass.config_entries,
            "async_forward_entry_unload",
            AsyncMock(return_value=True),
        ),
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await asyncio.wait_for(entered.wait(), 2)
        task = asyncio.create_task(hass.config_entries.async_reload(entry.entry_id))
        await asyncio.sleep(0)
        assert not task.done()
        finish.set()
        assert await task
        await hass.async_block_till_done()
        assert entry.state.value == "loaded"
        assert not hass.config_entries.flow.async_progress()
        await hass.config_entries.async_unload(entry.entry_id)


async def test_subject_signal_refresh_and_events_only_after_real_content_change():
    from edupage_api.lesson_plans import SubjectPlan, SubjectPlanTopic

    topic = SubjectPlanTopic(
        "t1",
        "Fractions",
        "Numbers",
        None,
        NOW.date(),
        (NOW.date(),),
        True,
        True,
        "latest_taught",
    )
    plan = SubjectPlan("p1", "2", "Math", "Teacher", (topic,))
    cache = LearningPlanCache()
    w = wrapper()
    d = data()
    fire = Mock()
    w.get_learning_plans.side_effect = lambda student, key, *a: (
        [plan] if key == "subject_plans" else []
    )
    await cache.update(w, STUDENT, d, NOW, fire)
    d["notifications"] = [signal("h_clearplany")]
    await cache.update(w, STUDENT, d, NOW + timedelta(minutes=3), fire)
    fire.assert_not_called()
    d["notifications"] = [signal("h_clearplany", 2)]
    plan = replace(plan, topics=(replace(topic, title="Decimals"),))
    await cache.update(w, STUDENT, d, NOW + timedelta(minutes=6), fire)
    assert fire.call_args.args[1]["source"] == "subject_plan"
    sensor = EduPageSubjectPlansSensor(
        Mock(data=d, last_update_success=True), d["student"]
    )
    assert sensor.native_value == 1
    assert (
        sensor.extra_state_attributes["subjects"][0]["current_topics"][0][
            "current_basis"
        ]
        == "latest_taught"
    )
    assert not sensor.extra_state_attributes["data_stale"]


async def test_both_entries_reload_together_no_failed_unload_or_auth(hass):
    await hass.async_start()
    entries = []
    students = [SimpleNamespace(person_id=n, name=f"Student {n}") for n in (1, 2)]
    for student in students:
        e = MockConfigEntry(
            domain=DOMAIN,
            data={
                "username": "parent",
                "subdomain": "school",
                "PHPSESSID": "same-session",
                "student_id": student.person_id,
                "student_name": student.name,
            },
            unique_id=f"child-{student.person_id}",
        )
        e.add_to_hass(hass)
        entries.append(e)
    active = 0
    seen = []

    async def plans(self, student, key, *args):
        nonlocal active
        active += 1
        assert active == 1
        seen.append(student.person_id)
        await asyncio.sleep(0.001)
        active -= 1
        return []

    async def collect(self, student, name, **kwargs):
        d = data()
        d["student"] = {"id": student.person_id, "name": name}
        return d

    with (
        patch.object(Edupage, "login", AsyncMock(return_value=True)),
        patch.object(Edupage, "get_students", AsyncMock(return_value=students)),
        patch.object(Edupage, "get_learning_plans", plans),
        patch.object(Edupage, "get_consultations", AsyncMock(return_value={})),
        patch(
            "custom_components.homeassistantedupage._collect_data", side_effect=collect
        ),
        patch.object(hass.config_entries, "async_forward_entry_setups", AsyncMock()),
        patch.object(
            hass.config_entries,
            "async_forward_entry_unload",
            AsyncMock(return_value=True),
        ),
    ):
        assert all(
            await asyncio.gather(
                *(hass.config_entries.async_setup(e.entry_id) for e in entries)
            )
        )
        await hass.async_block_till_done()
        assert all(
            await asyncio.gather(
                *(hass.config_entries.async_reload(e.entry_id) for e in entries)
            )
        )
        await hass.async_block_till_done()
        for e in entries:
            assert e.state.value == "loaded"
            assert (
                hass.data[DOMAIN][e.entry_id].data["student"]["id"]
                == e.data["student_id"]
            )
        assert set(seen) == {1, 2}
        assert not hass.config_entries.flow.async_progress()
        for e in entries:
            await hass.config_entries.async_unload(e.entry_id)


async def test_cancelled_plan_read_keeps_real_executor_under_session_lock(hass):
    import threading

    started = asyncio.Event()
    finish = threading.Event()
    lock = asyncio.Lock()
    loop = asyncio.get_running_loop()
    w = Edupage(hass)
    w.api = Mock()

    def read(*args):
        loop.call_soon_threadsafe(started.set)
        assert finish.wait(3)
        assert lock.locked()
        return []

    w.api.get_lesson_plans = read

    async def operation():
        async with lock:
            await w.get_learning_plans(STUDENT, "lesson_plans", NOW.date(), NOW.date())

    task = asyncio.create_task(operation())
    await asyncio.wait_for(started.wait(), 2)
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    assert lock.locked() and not task.done()
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not lock.locked() and not w.auth_failed
    w.api.switch_to_parent.assert_not_called()


async def test_generated_learning_ids_do_not_repeat_device_name(hass):
    from homeassistant.helpers.entity_platform import _async_derive_object_ids

    c = Mock(data=data(), last_update_success=True)
    entity = EduPageLessonCalendar(c, data()["student"])
    entity.internal_integration_suggested_object_id = None
    suggested, base = _async_derive_object_ids(entity, Mock(entity_namespace=None))
    assert suggested is None and base == "lessons"


async def test_migrate_only_duplicated_learning_registry_ids(hass):
    from homeassistant.helpers import entity_registry as er
    from custom_components.homeassistantedupage.learning_plans import (
        migrate_learning_entity_ids,
    )

    entry = MockConfigEntry(domain=DOMAIN, data={"student_id": 1})
    entry.add_to_hass(hass)
    registry = er.async_get(hass)
    entity = registry.async_get_or_create(
        "calendar",
        DOMAIN,
        "edupage_1_lessons",
        config_entry=entry,
        suggested_object_id="edupage_child_edupage_child_lessons",
    )
    custom = registry.async_get_or_create(
        "sensor",
        DOMAIN,
        "edupage_1_subject_plans",
        config_entry=entry,
        suggested_object_id="my_custom_plans",
    )
    old_id = entity.id
    migrate_learning_entity_ids(hass, entry)
    moved = registry.async_get("calendar.edupage_child_lessons")
    assert moved.id == old_id and moved.unique_id == "edupage_1_lessons"
    assert registry.async_get(custom.entity_id) is not None
    migrate_learning_entity_ids(hass, entry)  # idempotent on later reload
    assert registry.async_get("calendar.edupage_child_lessons").id == old_id
