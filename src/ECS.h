// Sam — ECS.h (Phase 3, Lesson 6 extraction)
// Mirrors Wicked Engine's wiECS.h core (wi::ecs): Entity is a plain
// uint64_t ID, one ComponentManager<T> per component type holding three
// parallel tight arrays (components / entities / lookup). Hot loops use
// operator[](index) with zero indirection; lookup is only for random
// access by entity. Named simplifications vs Wicked: std::vector /
// std::unordered_map instead of wi::vector / wi::unordered_map (custom
// allocator), no serialization / remapping, no component-manager registry.
#pragma once
#include <atomic>
#include <cassert>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sam::ecs {

using Entity = uint64_t;
inline constexpr Entity INVALID_ENTITY = 0;
inline constexpr size_t INVALID_INDEX = ~size_t(0);

// Wicked: static std::atomic<Entity> next{ INVALID_ENTITY + 1 } with
// fetch_add — thread-safe creation from any thread. Sam keeps that exact
// shape (the Lesson 6 clone used a plain counter; the real thing is cheap).
inline Entity CreateEntity() {
    static std::atomic<Entity> next{INVALID_ENTITY + 1};
    return next.fetch_add(1, std::memory_order_relaxed);
}

template <typename Component>
class ComponentManager final {
    // Three parallel, tightly-packed arrays. entities[i] owns
    // components[i]; lookup[entity] -> i is random access only.
    std::vector<Component> components;
    std::vector<Entity> entities;
    std::unordered_map<Entity, size_t> lookup;

public:
    explicit ComponentManager(size_t reservedCount = 0) {
        components.reserve(reservedCount);
        entities.reserve(reservedCount);
    }

    Component& Create(Entity entity) {
        assert(entity != INVALID_ENTITY);
        assert(lookup.find(entity) == lookup.end()); // one per entity
        lookup.insert({entity, components.size()});
        components.emplace_back();
        entities.push_back(entity);
        return components.back();
    }

    // Wicked's Remove: O(1) swap-with-last keeps the arrays dense; the
    // moved component's lookup entry is re-pointed at the hole. Order is
    // NOT preserved (Wicked also has Remove_KeepSorted for that; Sam
    // does not need it yet — named simplification).
    void Remove(Entity entity) {
        auto it = lookup.find(entity);
        if (it == lookup.end()) return;
        const size_t index = it->second;
        if (index + 1 < components.size()) {
            components[index] = std::move(components.back());
            entities[index] = entities.back();
            lookup[entities[index]] = index;
        }
        components.pop_back();
        entities.pop_back();
        lookup.erase(entity);
    }

    bool Contains(Entity entity) const { return lookup.find(entity) != lookup.end(); }

    Component* GetComponent(Entity entity) {
        auto it = lookup.find(entity);
        return it == lookup.end() ? nullptr : &components[it->second];
    }
    const Component* GetComponent(Entity entity) const {
        auto it = lookup.find(entity);
        return it == lookup.end() ? nullptr : &components[it->second];
    }
    size_t GetIndex(Entity entity) const {
        auto it = lookup.find(entity);
        return it == lookup.end() ? INVALID_INDEX : it->second;
    }

    size_t GetCount() const { return components.size(); }
    Entity GetEntity(size_t index) const { return entities[index]; }
    const std::vector<Entity>& GetEntityArray() const { return entities; }

    // The hot path: direct index, zero indirection.
    Component& operator[](size_t index) { return components[index]; }
    const Component& operator[](size_t index) const { return components[index]; }
};

} // namespace sam::ecs
