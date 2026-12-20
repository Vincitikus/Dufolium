// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

package io.github.dufolium.adapters

import android.view.LayoutInflater
import android.view.ViewGroup
import io.github.dufolium.databinding.ListItemAddonBinding
import io.github.dufolium.model.Patch
import io.github.dufolium.model.PatchType
import io.github.dufolium.model.AddonViewModel
import io.github.dufolium.viewholder.AbstractViewHolder

class AddonAdapter(val addonViewModel: AddonViewModel) :
    AbstractDiffAdapter<Patch, AddonAdapter.AddonViewHolder>() {
    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): AddonViewHolder {
        ListItemAddonBinding.inflate(LayoutInflater.from(parent.context), parent, false)
            .also { return AddonViewHolder(it) }
    }

    inner class AddonViewHolder(val binding: ListItemAddonBinding) :
        AbstractViewHolder<Patch>(binding) {
        override fun bind(model: Patch) {
            binding.addonCard.setOnClickListener {
                binding.addonSwitch.performClick()
            }
            binding.title.text = model.name
            binding.version.text = model.version
            binding.addonSwitch.isChecked = model.enabled

            binding.addonSwitch.setOnCheckedChangeListener { _, checked ->
                if (PatchType.from(model.type) == PatchType.Update && checked) {
                    addonViewModel.enableOnlyThisUpdate(model)
                    notifyDataSetChanged()
                } else {
                    model.enabled = checked
                }
            }

            val canDelete = model.isRemovable
            binding.deleteCard.isEnabled = canDelete
            binding.buttonDelete.isEnabled = canDelete
            binding.deleteCard.alpha = if (canDelete) 1f else 0.38f

            if (canDelete) {
                val deleteAction = {
                    addonViewModel.setAddonToDelete(model)
                }
                binding.deleteCard.setOnClickListener { deleteAction() }
                binding.buttonDelete.setOnClickListener { deleteAction() }
            } else {
                binding.deleteCard.setOnClickListener(null)
                binding.buttonDelete.setOnClickListener(null)
            }
        }
    }
}
